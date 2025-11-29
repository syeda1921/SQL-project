from dotenv import load_dotenv
import os
import asyncio
import chainlit as cl
import pandas as pd
import io
import sqlite3
import re

from agents import (
    Agent,
    InputGuardrail,
    GuardrailFunctionOutput,
    Runner,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    set_tracing_disabled,
)
from pydantic import BaseModel, Field

# --- Google Generative AI (legacy SDK) ---
from google.generativeai import configure, GenerativeModel

# ----------------------------
# Load API key
# ----------------------------
load_dotenv()
GEMINI_API_KEYS = os.getenv("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEYS")

if not GEMINI_API_KEYS:
    raise ValueError("❌ GEMINI_API_KEYS missing in environment/.env")
else:
    print("✅ GEMINI_API_KEYS loaded")

configure(api_key=GEMINI_API_KEYS)

try:
    model = GenerativeModel(model_name="gemini-2.5-flash")
    print("✅ Gemini 2.5 Flash initialized")
except Exception as e:
    print(f"Error initializing Gemini model: {e}")

# ----------------------------
# SQLite Database Setup
# ----------------------------
DB_PATH = "/app/database.db"
conn = sqlite3.connect(DB_PATH)

def create_table_from_df(df, table_name="user_data"):
    """Create or replace a table from DataFrame in SQLite."""
    df.to_sql(table_name, conn, if_exists="replace", index=False)

def get_sqlite_columns(conn, table="user_data"):
    """Return a list of column names from a SQLite table."""
    cur = conn.execute(f'PRAGMA table_info("{table}")')
    return [row[1] for row in cur.fetchall()]

def resolve_column(user_phrase, columns):
    """Map a user phrase to an actual column name (case-insensitive, fuzzy)."""
    lower_cols = {c.lower(): c for c in columns}
    key = user_phrase.strip().lower()
    if key in lower_cols:
        return lower_cols[key]
    key2 = re.sub(r"\s+", " ", key.replace("column", "").strip())
    if key2 in lower_cols:
        return lower_cols[key2]
    for c in columns:
        if key2 in c.lower():
            return c
    return None

# ----------------------------
# Agent Setup
# ----------------------------
set_tracing_disabled(disabled=True)

external_client: AsyncOpenAI = AsyncOpenAI(
    api_key=GEMINI_API_KEYS,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

llm_model: OpenAIChatCompletionsModel = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=external_client,
)

llm_model.default_kwargs = {
    "temperature": 0.6,
    "max_tokens": 2048,
}

# ----------------------------
# Guardrail definition
# ----------------------------
class PoliticsOutput(BaseModel):
    is_political_question: bool = Field(
        ..., description="True if input is a political question"
    )
    reasoning: str

guardrail_agent = Agent(
    name="Guardrail",
    instructions=(
        "You are a classifier. Determine if the input is a political question. "
        "Set is_political_question=True if the message involves elections, public policy, "
        "governments, political parties, political figures, legislation, geopolitical conflicts "
        "(e.g., wars like Ukraine/Russia), civic processes, or advocacy. "
        "Otherwise set it to False. Return a brief reasoning."
    ),
    output_type=PoliticsOutput,
    model=llm_model,
)

async def political_guardrail(ctx, agent, input_data):
    result = await Runner.run(guardrail_agent, input_data, context=ctx.context)
    final_output = result.final_output_as(PoliticsOutput)
    print("[Guardrail]", final_output)
    return GuardrailFunctionOutput(
        output_info=final_output,
        tripwire_triggered=final_output.is_political_question,
    )

# ----------------------------
# Single General Assistant Agent
# ----------------------------
assistant_agent = Agent(
    name="Assistant",
    handoff_description="General assistant for all non-political questions.",
    instructions=(
        "You are a helpful AI assistant. Answer the user's questions directly and clearly. "
        "The system can load CSV/Excel files and show previews or summaries in the chat. "
        "Use that information when the user asks about their data. "
        "Do NOT say that you cannot read files; instead, reason based on the data summaries "
        "and any information the system has printed in the conversation."
    ),
    model=llm_model,
)

# ----------------------------
# Chat Memory
# ----------------------------
conversation: list = []

# ===================================================================
# File loading helper (CSV + multi-sheet Excel)
# ===================================================================
async def load_dataframe_from_upload(upload):
    """Helper function to load CSV or Excel files and return the first DataFrame"""
    name = getattr(upload, "name", "file")
    mime = getattr(upload, "mime", "") or ""
    content = getattr(upload, "content", None)
    path = getattr(upload, "path", None)

    table_names = []

    # In-memory content (typical in Chainlit)
    if content is not None:
        data = content
        if isinstance(data, str):
            data = data.encode("utf-8")

        # Handle CSV
        if name.lower().endswith(".csv"):
            df = pd.read_csv(io.BytesIO(data))
            table_names = ["user_data"]
            cl.user_session.set("table_names", table_names)
            return df
        
        # Handle Excel
        elif name.lower().endswith((".xlsx", ".xlsm", ".xltx", ".xltm", ".xls")):
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine="openpyxl")
            first_df = None
            for idx, (sheet_name, sdf) in enumerate(sheets.items()):
                tname = f"sheet_{idx+1}"
                create_table_from_df(sdf, tname)
                table_names.append(tname)
                if first_df is None:
                    first_df = sdf

            cl.user_session.set("table_names", table_names)

            if first_df is None:
                raise ValueError("Excel file contained no readable sheets.")
            return first_df

        else:
            raise ValueError("Unsupported file type. Please upload CSV or Excel.")
    
    # Fallback: path-based file loading
    if path and os.path.exists(path):
        lower = name.lower()

        if lower.endswith(".csv"):
            df = pd.read_csv(path)
            table_names = ["user_data"]
            cl.user_session.set("table_names", table_names)
            return df

        elif lower.endswith((".xlsx", ".xlsm", ".xltx", ".xltm", ".xls")):
            sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
            first_df = None
            for idx, (sheet_name, sdf) in enumerate(sheets.items()):
                tname = f"sheet_{idx+1}"
                create_table_from_df(sdf, tname)
                table_names.append(tname)
                if first_df is None:
                    first_df = sdf

            cl.user_session.set("table_names", table_names)

            if first_df is None:
                raise ValueError("Excel file contained no readable sheets.")
            return first_df

        else:
            raise ValueError("Unsupported file type. Please upload CSV or Excel.")

    raise ValueError("Could not access uploaded file contents.")

# ===================================================================
# SQL Query helper
# ===================================================================
def parse_sql_query(user_input, columns, table_name="user_data"):
    """
    Handle SQL queries with WHERE, LIKE, IN, BETWEEN, HAVING dynamically.
    """
    text = user_input.strip().lower()

    # Handle WHERE clause
    sql_conditions = []
    params = []

    m_where = re.search(r"where\s+(.+)", text)
    if m_where:
        condition_text = m_where.group(1).strip()
        conditions = re.split(r"\s+and\s+", condition_text)

        for condition in conditions:
            m = re.match(r'(.+?)\s*(is|=|>=|<=|>|<)\s*(.+)$', condition)
            if m:
                col_phrase, op, val_raw = m.group(1).strip(), m.group(2), m.group(3).strip().strip('"\'')
                col = resolve_column(col_phrase, columns)
                if not col:
                    return None, f"❌ Could not find column: `{col_phrase}`. Available columns: {columns}"

                # Handle string vs numeric values
                if re.match(r"-?\d+", val_raw):
                    val = int(val_raw)
                else:
                    val = val_raw
                sql_conditions.append(f'"{col}" {op} ?')
                params.append(val)

    if sql_conditions:
        sql_query = f'SELECT * FROM "{table_name}" WHERE ' + " AND ".join(sql_conditions)
        return sql_query, params

    return None, None

# ===================================================================
# Main message handler
# ===================================================================

@cl.on_message
async def on_message(message: cl.Message):
    global conversation
    user_input = message.content
    lowered = user_input.lower()
    last_df = cl.user_session.get("last_df")

    # ----- File attached by user -----
    if message.elements:
        for el in message.elements:
            try:
                df = await load_dataframe_from_upload(el)
                
                # Ensure the dataframe is loaded successfully
                if df is not None:
                    cl.user_session.set("last_df", df)
                    await cl.Message(
                        content=(
                            f"📄 Loaded **{getattr(el, 'name', 'file')}** — "
                            f"{df.shape[0]} rows × {df.shape[1]} columns.\n"
                            f"Here are the first rows:\n"
                            f"{df.head().to_markdown(index=False)}"
                        )
                    ).send()
                else:
                    await cl.Message(content="❌ The file could not be processed. Please try uploading a valid CSV or Excel file.").send()
                return
            except Exception as e:
                await cl.Message(
                    content=f"❌ Couldn't read file **{getattr(el, 'name', 'file')}**:\n`{e}`"
                ).send()
                return

    try:
        # -------- Guardrail --------
        guardrail_result = await Runner.run(guardrail_agent, user_input)
        guardrail_output = guardrail_result.final_output_as(PoliticsOutput)

        if guardrail_output.is_political_question:
            await cl.Message(
                content="⚠️ Sorry, political topics are not supported. Please ask something else."
            ).send()
            return

        # Store user message
        conversation.append({"role": "user", "content": user_input})

        last_df = cl.user_session.get("last_df")
        lowered = user_input.lower()

        data_keywords = [
            "show me", "where", "sum", "group by", "filter",
            "records", "rows", "order by", "select", "from",
            "join", "having", "like", "in", "between", "split"
        ]

        is_data_question = (
            last_df is not None and any(kw in lowered for kw in data_keywords)
        )

        # ==================================================
        # PATH A: Data / SQL / transformation logic
        # ==================================================
        if is_data_question:
            # Get tables & main table
            table_names = cl.user_session.get("table_names") or ["user_data"]
            main_table = table_names[0]
            columns = get_sqlite_columns(conn, main_table)

            # 0) Try dynamic JOIN based on common columns
            join_sql, join_params = try_join_tables(user_input, table_names, conn)
            if join_sql:
                try:
                    df = pd.read_sql_query(
                        join_sql,
                        conn,
                        params=join_params if join_params else None
                    )
                    cl.user_session.set("last_df", df)
                    await cl.Message(
                        content=(
                            "✅ Join executed.\n"
                            f"{df.head().to_markdown(index=False)}"
                        )
                    ).send()
                    conversation.append({
                        "role": "assistant",
                        "content": f"(JOIN result preview for: {user_input})"
                    })
                    return
                except Exception as e:
                    await cl.Message(
                        content=(
                            f"❌ SQL error during join: `{e}`\n"
                            f"Query: `{join_sql}`\n"
                            f"Params: `{join_params}`"
                        )
                    ).send()
                    return

            # 1) Try split-column command
            new_df, split_msg = try_split_column_command(user_input, last_df, columns)
            if new_df is not None:
                cl.user_session.set("last_df", new_df)
                create_table_from_df(new_df, table_names[0])
                await cl.Message(content=split_msg).send()
                conversation.append({
                    "role": "assistant",
                    "content": "(Applied split-column operation)"
                })
                return
            elif split_msg is not None:
                await cl.Message(content=split_msg).send()
                return

            # 2) Try simple WHERE
            sql_query, params = parse_sql_query(user_input, columns, table_names[0])
            if sql_query:
                try:
                    df = pd.read_sql_query(
                        sql_query,
                        conn,
                        params=params if params else None
                    )
                    cl.user_session.set("last_df", df)
                    await cl.Message(
                        content=(
                            "✅ Query executed.\n"
                            f"{df.head().to_markdown(index=False)}"
                        )
                    ).send()
                    conversation.append({
                        "role": "assistant",
                        "content": f"(SQL result preview for: {user_input})"
                    })
                    return
                except Exception as e:
                    await cl.Message(
                        content=(
                            f"❌ SQL error: `{e}`\n"
                            f"Query: `{sql_query}`\n"
                            f"Params: `{params}`"
                        )
                    ).send()
                    return

            # If no SQL query matched
            await cl.Message(
                content=(
                    "❌ The request looked like a data/SQL question, but it could not be parsed.\n"
                    f"Available columns in `{main_table}`: {columns}\n"
                    "Example: `Show me all records where some_column is some_value`."
                )
            ).send()
            return

    except Exception as e:
        await cl.Message(content=f"❌ Error: {e}").send()
        return

    # Normal assistant reply
    conversation.append({"role": "assistant", "content": response.final_output})
    await cl.Message(content=response.final_output).send()
