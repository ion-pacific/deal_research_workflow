-- 007: AI tool usage log (logs schema).
-- Who used which AI surface, which tool, when, and whether it worked.
-- Deliberately NO tool arguments or outputs: they can carry sensitive text
-- (search terms, document bodies). Writers: app/services/usage_log.py.
--   surface 'mcp'  = Ion Deal Research connector (claude.ai / Claude Code)
--   surface 'todd' = Todd the Walrus (Slack)
--   surface 'web'  = deal-research web chat

CREATE SCHEMA IF NOT EXISTS logs;

CREATE TABLE IF NOT EXISTS logs.ai_tool_call (
    id               BIGSERIAL PRIMARY KEY,
    occurred_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    surface          TEXT NOT NULL CHECK (surface IN ('mcp','todd','web')),
    user_email       TEXT,
    user_name        TEXT,
    tool_name        TEXT NOT NULL,
    ok               BOOLEAN NOT NULL,
    duration_ms      INTEGER,
    error            TEXT,
    client_name      TEXT,             -- MCP clientInfo.name (e.g. claude-ai)
    conversation_ref TEXT,             -- Todd conversation id / web session id
    service          TEXT              -- RENDER_SERVICE_NAME of the writer
);
CREATE INDEX IF NOT EXISTS ai_tool_call_time_idx ON logs.ai_tool_call (occurred_at DESC);
CREATE INDEX IF NOT EXISTS ai_tool_call_user_idx ON logs.ai_tool_call (user_email, occurred_at DESC);
CREATE INDEX IF NOT EXISTS ai_tool_call_tool_idx ON logs.ai_tool_call (tool_name, occurred_at DESC);

-- One row per message a person sends Todd or the web chat (a turn may make
-- zero or many tool calls). MCP turns happen inside Claude and are not visible.
CREATE TABLE IF NOT EXISTS logs.ai_chat_turn (
    id               BIGSERIAL PRIMARY KEY,
    occurred_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    surface          TEXT NOT NULL CHECK (surface IN ('todd','web')),
    user_email       TEXT,
    ok               BOOLEAN NOT NULL,
    duration_ms      INTEGER,
    tool_calls       INTEGER NOT NULL DEFAULT 0,
    error            TEXT,
    conversation_ref TEXT,
    service          TEXT
);
CREATE INDEX IF NOT EXISTS ai_chat_turn_time_idx ON logs.ai_chat_turn (occurred_at DESC);
CREATE INDEX IF NOT EXISTS ai_chat_turn_user_idx ON logs.ai_chat_turn (user_email, occurred_at DESC);

-- Daily rollup for dashboards / the LP AI-strategy slide.
CREATE OR REPLACE VIEW logs.ai_usage_daily AS
SELECT date_trunc('day', occurred_at)::date AS day,
       surface,
       lower(user_email)                     AS user_email,
       count(*)                              AS tool_calls,
       count(DISTINCT tool_name)             AS distinct_tools,
       count(*) FILTER (WHERE NOT ok)        AS failed_calls
  FROM logs.ai_tool_call
 GROUP BY 1, 2, 3;
