-- 008: no silent truncation in the Todd/IDR dossier functions.
--
-- Trigger (2026-12-18): Michael asked Claude (via Ion Deal Research) how
-- much we have invested in Moove. org_portfolio_status reported
-- as_counterparty.count = 6 but returned only 5 deals (LIMIT 5, newest
-- first), so Project Ostrich (I) silently dropped out of the answer.
--
-- Changes (all additive; existing keys keep their shape):
--   org_portfolio_status: counterparty/underlying lists return every
--     holding (200 safety cap), via-manager list 25; every list object
--     gains `returned` and `truncated`.
--   org_deal_history: lists capped at 100 (was 10); adds
--     as_counterparty_count / as_underlying_count and *_truncated.
--   org_ion_contacts: adds total_contacts next to the top-5 list.
-- Bodies are taken from the LIVE definitions (pg_get_functiondef), not
-- from 002/006, which have drifted.

CREATE OR REPLACE FUNCTION dealcloud.org_portfolio_status(org_ids integer[])
 RETURNS jsonb
 LANGUAGE sql
 STABLE
AS $function$
WITH
counterparty_all AS (
    SELECT d.id AS deal_id, d.name, d.transaction_type, d.status,
           d.new_deal_date AS date
      FROM dealcloud.deal d
     WHERE d.organization_id = ANY(org_ids)
       AND d.status IN ('Portfolio Company', 'Partnership')
),
counterparty_top AS (
    SELECT * FROM counterparty_all
     ORDER BY date DESC NULLS LAST, deal_id DESC
     LIMIT 200  -- safety cap only; `truncated` says when it bites
),
underlying_all AS (
    -- Include both is_underlying and is_value_driver. DealCloud's two
    -- source fields (Organization.RelatedDeal -> is_underlying,
    -- Deal.Companiesexposure -> is_value_driver) aren't perfectly
    -- consistent: ~100 DUC rows have only is_value_driver=TRUE. The
    -- design intent is that every value driver is also an underlying
    -- company. So treat any DUC row as a portfolio-relationship signal.
    SELECT d.id AS deal_id, d.name AS deal_name,
           d.organization_id AS parent_org_id,
           o_parent.name      AS parent_org_name,
           d.status, d.new_deal_date AS date,
           duc.connection_source,
           duc.derived_n_docs,
           duc.is_value_driver
      FROM dealcloud.deal_underlying_company duc
      JOIN dealcloud.deal d ON d.id = duc.deal_id
      LEFT JOIN dealcloud.organization o_parent ON o_parent.id = d.organization_id
     WHERE duc.organization_id = ANY(org_ids)
       AND (duc.is_underlying = TRUE OR duc.is_value_driver = TRUE)
       AND d.status IN ('Portfolio Company', 'Partnership')
),
underlying_top AS (
    -- Sort dealcloud-confirmed rows ahead of llm_derived-only ones, then
    -- by date. Keeps highest-confidence positions visible first.
    SELECT * FROM underlying_all
     ORDER BY (connection_source = 'llm_derived') ASC,
              date DESC NULLS LAST, deal_id DESC
     LIMIT 200  -- safety cap only; `truncated` says when it bites
),
-- Manager look-through: the org sits in the portfolio of a fund manager
-- that is the COUNTERPARTY of a deal we hold, per organization_portfolio
-- (investor -> portfolio edges built from that manager's OTHER deals'
-- underlying companies). Deliberately weaker than underlying_all and
-- NOT counted in in_portfolio: the source deal is often a different
-- vintage from the one we hold. Rows already in underlying_all are
-- excluded so each holding is reported once.
via_manager_all AS (
    SELECT hd.id               AS held_deal_id,
           hd.name             AS held_deal_name,
           hd.status           AS held_deal_status,
           hd.organization_id  AS manager_org_id,
           o_mgr.name          AS manager_org_name,
           op.is_value_driver,
           (SELECT jsonb_agg(jsonb_build_object(
                       'deal_id', sd.id, 'deal_name', sd.name,
                       'status', sd.status)
                     ORDER BY sd.new_deal_date DESC NULLS LAST)
              FROM dealcloud.deal sd
             WHERE sd.id = ANY(op.deal_ids)) AS source_deals
      FROM dealcloud.organization_portfolio op
      JOIN dealcloud.deal hd
           ON hd.organization_id = op.investor_org_id
          AND hd.status IN ('Portfolio Company', 'Partnership')
      LEFT JOIN dealcloud.organization o_mgr ON o_mgr.id = hd.organization_id
     WHERE op.portfolio_org_id = ANY(org_ids)
       AND NOT EXISTS (SELECT 1 FROM underlying_all u WHERE u.deal_id = hd.id)
),
via_manager_top AS (
    SELECT * FROM via_manager_all
     ORDER BY held_deal_id DESC
     LIMIT 25
),
-- Documents linked to the bundle, via organization_entity. The denorm
-- table replaces the prior alias->document_organization_alias hop.
-- DISTINCT because organization_entity is keyed on (org, type, id, alias)
-- so a doc matching multiple aliases for the same org appears N times.
target_doc_ids AS (
    SELECT DISTINCT entity_id AS doc_id
      FROM dealcloud.organization_entity
     WHERE organization_id = ANY(org_ids)
       AND entity_type = 'document'
),
-- Cap: skip docs that mention >10 distinct orgs. Those are firm-level
-- overview decks / fund summaries, not deal-specific evidence.
target_doc_ids_filtered AS (
    SELECT td.doc_id
      FROM target_doc_ids td
     WHERE (
        SELECT COUNT(DISTINCT organization_id)
          FROM dealcloud.organization_entity
         WHERE entity_type = 'document'
           AND entity_id = td.doc_id
     ) <= 10
),
dc_counterparty_orgs AS (
    SELECT DISTINCT organization_id
      FROM dealcloud.deal
     WHERE organization_id IS NOT NULL
),
hint_pairs AS (
    -- (document, co-mentioned DC counterparty) pairs, post-cap. We
    -- DISTINCT on (doc, other_org) because the same other_org may match
    -- the doc through multiple aliases.
    SELECT DISTINCT td.doc_id,
           oe_other.organization_id AS co_org_id,
           o_other.name             AS co_org_name
      FROM target_doc_ids_filtered td
      JOIN dealcloud.organization_entity oe_other
           ON oe_other.entity_type = 'document'
          AND oe_other.entity_id   = td.doc_id
      JOIN dealcloud.organization o_other
           ON o_other.id = oe_other.organization_id
     WHERE oe_other.organization_id IN (SELECT organization_id FROM dc_counterparty_orgs)
       AND NOT (oe_other.organization_id = ANY(org_ids))
),
hint_top AS (
    SELECT hp.doc_id        AS document_id,
           doc.name          AS document_name,
           hp.co_org_id      AS co_mentioned_dc_org_id,
           hp.co_org_name    AS co_mentioned_dc_org_name,
           LEFT(COALESCE(doc.summary, ''), 200) AS context_snippet
      FROM hint_pairs hp
      JOIN dealcloud.document doc ON doc.id = hp.doc_id
     ORDER BY doc.modified_at DESC NULLS LAST
     LIMIT 3
)
SELECT jsonb_build_object(
    'in_portfolio',
        ((SELECT COUNT(*) FROM counterparty_all) > 0
         OR (SELECT COUNT(*) FROM underlying_all) > 0),
    'as_counterparty', jsonb_build_object(
        'count', (SELECT COUNT(*) FROM counterparty_all),
        'returned', (SELECT COUNT(*) FROM counterparty_top),
        'truncated', (SELECT COUNT(*) FROM counterparty_all) > (SELECT COUNT(*) FROM counterparty_top),
        'deals', COALESCE(
            (SELECT jsonb_agg(to_jsonb(c)) FROM counterparty_top c),
            '[]'::jsonb)
    ),
    'as_underlying', jsonb_build_object(
        'count', (SELECT COUNT(*) FROM underlying_all),
        'returned', (SELECT COUNT(*) FROM underlying_top),
        'truncated', (SELECT COUNT(*) FROM underlying_all) > (SELECT COUNT(*) FROM underlying_top),
        'deals', COALESCE(
            (SELECT jsonb_agg(to_jsonb(u)) FROM underlying_top u),
            '[]'::jsonb)
    ),
    'via_counterparty_manager_portfolio', jsonb_build_object(
        'count', (SELECT COUNT(*) FROM via_manager_all),
        'returned', (SELECT COUNT(*) FROM via_manager_top),
        'truncated', (SELECT COUNT(*) FROM via_manager_all) > (SELECT COUNT(*) FROM via_manager_top),
        'deals', COALESCE(
            (SELECT jsonb_agg(to_jsonb(v)) FROM via_manager_top v),
            '[]'::jsonb)
    ),
    'doc_only_underlying_hints', jsonb_build_object(
        'count', (SELECT COUNT(*) FROM hint_pairs),
        'returned', (SELECT COUNT(*) FROM hint_top),
        'truncated', (SELECT COUNT(*) FROM hint_pairs) > (SELECT COUNT(*) FROM hint_top),
        'samples', COALESCE(
            (SELECT jsonb_agg(to_jsonb(h)) FROM hint_top h),
            '[]'::jsonb)
    )
);
$function$;

CREATE OR REPLACE FUNCTION dealcloud.org_deal_history(org_ids integer[])
 RETURNS jsonb
 LANGUAGE sql
 STABLE
AS $function$
WITH
counterparty_all AS (
    SELECT d.id AS deal_id, d.name, d.transaction_type, d.status,
           d.new_deal_date AS date
      FROM dealcloud.deal d
     WHERE d.organization_id = ANY(org_ids)
),
counterparty_top AS (
    SELECT * FROM counterparty_all
     ORDER BY date DESC NULLS LAST, deal_id DESC
     LIMIT 100  -- safety cap only; *_truncated says when it bites
),
underlying_all AS (
    -- See Q1's underlying_all comment re: is_underlying vs is_value_driver.
    SELECT d.id AS deal_id, d.name AS deal_name,
           o_parent.name AS parent_org_name,
           d.status, d.new_deal_date AS date,
           duc.connection_source,
           duc.derived_n_docs,
           duc.is_value_driver
      FROM dealcloud.deal_underlying_company duc
      JOIN dealcloud.deal d ON d.id = duc.deal_id
      LEFT JOIN dealcloud.organization o_parent ON o_parent.id = d.organization_id
     WHERE duc.organization_id = ANY(org_ids)
       AND (duc.is_underlying = TRUE OR duc.is_value_driver = TRUE)
),
underlying_top AS (
    SELECT * FROM underlying_all
     ORDER BY (connection_source = 'llm_derived') ASC,
              date DESC NULLS LAST, deal_id DESC
     LIMIT 100  -- safety cap only; *_truncated says when it bites
),
status_breakdown AS (
    SELECT COALESCE(d.status, 'Unknown') AS status, COUNT(*) AS n
      FROM (
            SELECT status FROM counterparty_all
            UNION ALL
            SELECT status FROM underlying_all
      ) d
     GROUP BY 1
)
SELECT jsonb_build_object(
    'assessed',
        ((SELECT COUNT(*) FROM counterparty_all) > 0
         OR (SELECT COUNT(*) FROM underlying_all) > 0),
    'deals_total',
        ((SELECT COUNT(*) FROM counterparty_all)
         + (SELECT COUNT(*) FROM underlying_all)),
    'by_status', COALESCE(
        (SELECT jsonb_object_agg(status, n) FROM status_breakdown),
        '{}'::jsonb),
    'as_counterparty_count', (SELECT COUNT(*) FROM counterparty_all),
    'as_counterparty_truncated',
        (SELECT COUNT(*) FROM counterparty_all) > (SELECT COUNT(*) FROM counterparty_top),
    'as_underlying_count', (SELECT COUNT(*) FROM underlying_all),
    'as_underlying_truncated',
        (SELECT COUNT(*) FROM underlying_all) > (SELECT COUNT(*) FROM underlying_top),
    'as_counterparty', COALESCE(
        (SELECT jsonb_agg(to_jsonb(c)) FROM counterparty_top c),
        '[]'::jsonb),
    'as_underlying', COALESCE(
        (SELECT jsonb_agg(to_jsonb(u)) FROM underlying_top u),
        '[]'::jsonb)
);
$function$;

CREATE OR REPLACE FUNCTION dealcloud.org_ion_contacts(org_ids integer[])
 RETURNS jsonb
 LANGUAGE sql
 STABLE
AS $function$
WITH
-- Distinct entity-id sets for the bundle. Reading from
-- organization_entity directly with DISTINCT collapses the alias hop
-- and avoids N-fold over-counting when an entity matches multiple
-- aliases of the same org.
org_threads AS (
    SELECT DISTINCT entity_id AS thread_id
      FROM dealcloud.organization_entity
     WHERE organization_id = ANY(org_ids)
       AND entity_type = 'email_thread'
),
org_events AS (
    SELECT DISTINCT entity_id AS event_id
      FROM dealcloud.organization_entity
     WHERE organization_id = ANY(org_ids)
       AND entity_type = 'calendar_event'
),
org_slack AS (
    SELECT DISTINCT entity_id AS message_group_id
      FROM dealcloud.organization_entity
     WHERE organization_id = ANY(org_ids)
       AND entity_type = 'slack_message_group'
),
-- Email touches per Ion email
email_touches AS (
    SELECT etp.email AS ion_email,
           MAX(etp.name) AS ion_name,
           SUM(CASE WHEN etp.message_count > 0 THEN 1 ELSE 0 END)::INT  AS active,
           SUM(CASE WHEN etp.message_count = 0 THEN 1 ELSE 0 END)::INT  AS passive,
           MIN(et.first_message_at) AS first_touch,
           MAX(et.last_message_at)  AS last_touch
      FROM org_threads t
      JOIN dealcloud.email_thread et ON et.id = t.thread_id
      JOIN dealcloud.email_thread_participant etp ON etp.thread_id = et.id
     WHERE etp.is_internal = TRUE
     GROUP BY etp.email
),
-- Calendar touches per Ion email
calendar_touches AS (
    SELECT cep.email AS ion_email,
           MAX(cep.name) AS ion_name,
           SUM(CASE WHEN cep.is_organizer
                       OR cep.response_status IN ('accepted','tentativelyAccepted')
                    THEN 1 ELSE 0 END)::INT AS active,
           SUM(CASE WHEN NOT (cep.is_organizer
                       OR cep.response_status IN ('accepted','tentativelyAccepted'))
                    THEN 1 ELSE 0 END)::INT AS passive,
           MIN(ce.start_time) AS first_touch,
           MAX(ce.start_time) AS last_touch
      FROM org_events e
      JOIN dealcloud.calendar_event ce ON ce.id = e.event_id
      JOIN dealcloud.calendar_event_participant cep ON cep.event_id = ce.id
     WHERE cep.is_internal = TRUE
     GROUP BY cep.email
),
-- DC communications per Ion email (all active by definition)
comm_touches AS (
    SELECT ce.employee_email AS ion_email,
           MAX(ce.employee_name) AS ion_name,
           COUNT(*)::INT AS active,
           0::INT        AS passive,
           MIN(c.date)   AS first_touch,
           MAX(c.date)   AS last_touch
      FROM dealcloud.communication_organization co
      JOIN dealcloud.communication c ON c.id = co.communication_id
      JOIN dealcloud.communication_employee ce ON ce.communication_id = c.id
     WHERE co.organization_id = ANY(org_ids)
     GROUP BY ce.employee_email
),
unioned AS (
    SELECT ion_email, ion_name, 'email'  AS channel, active, passive,
           first_touch, last_touch FROM email_touches
    UNION ALL
    SELECT ion_email, ion_name, 'calendar', active, passive,
           first_touch, last_touch FROM calendar_touches
    UNION ALL
    SELECT ion_email, ion_name, 'dc_communication', active, passive,
           first_touch, last_touch FROM comm_touches
),
per_contact AS (
    SELECT ion_email,
           MAX(ion_name) AS ion_name,
           SUM(active)::INT  AS active_total,
           SUM(passive)::INT AS passive_total,
           jsonb_object_agg(channel, active)
                FILTER (WHERE active > 0)  AS by_channel_active,
           jsonb_object_agg(channel, passive)
                FILTER (WHERE passive > 0) AS by_channel_passive,
           MIN(first_touch) AS first_touch,
           MAX(last_touch)  AS last_touch
      FROM unioned
     WHERE ion_email IS NOT NULL
     GROUP BY ion_email
),
top_contacts AS (
    SELECT * FROM per_contact
     ORDER BY (active_total > 0) DESC,
              active_total DESC,
              passive_total DESC,
              last_touch DESC NULLS LAST
     LIMIT 5
),
top_contacts_json AS (
    SELECT jsonb_build_object(
        'ion_email',          ion_email,
        'ion_name',           ion_name,
        'active_touches',     active_total,
        'passive_touches',    passive_total,
        'by_channel_active',  COALESCE(by_channel_active,  '{}'::jsonb),
        'by_channel_passive', COALESCE(by_channel_passive, '{}'::jsonb),
        'first_touch',        first_touch,
        'last_touch',         last_touch
    ) AS j
      FROM top_contacts
),
-- Last-touch-by-channel: pick the most recent thread/event/comm/slack
-- linked to the org bundle, return a small label.
last_email AS (
    SELECT et.last_message_at AS date,
           et.subject          AS subject_or_summary
      FROM org_threads t
      JOIN dealcloud.email_thread et ON et.id = t.thread_id
     ORDER BY et.last_message_at DESC NULLS LAST LIMIT 1
),
last_calendar AS (
    SELECT ce.start_time AS date, ce.subject AS subject
      FROM org_events e
      JOIN dealcloud.calendar_event ce ON ce.id = e.event_id
     ORDER BY ce.start_time DESC NULLS LAST LIMIT 1
),
last_slack AS (
    SELECT TO_TIMESTAMP(CAST(SPLIT_PART(smg.last_ts, '.', 1) AS BIGINT)) AS date,
           sc.name AS channel,
           LEFT(COALESCE(smg.summary, ''), 200) AS summary
      FROM org_slack s
      JOIN dealcloud.slack_message_group smg ON smg.id = s.message_group_id
      JOIN dealcloud.slack_channel sc ON sc.id = smg.channel_id
     WHERE smg.last_ts ~ '^[0-9]+(\.[0-9]+)?$'
     ORDER BY smg.last_ts DESC LIMIT 1
),
last_comm AS (
    SELECT c.date, c.communication_type AS type, c.subject
      FROM dealcloud.communication_organization co
      JOIN dealcloud.communication c ON c.id = co.communication_id
     WHERE co.organization_id = ANY(org_ids)
     ORDER BY c.date DESC NULLS LAST LIMIT 1
)
SELECT jsonb_build_object(
    'top_contacts', COALESCE(
        (SELECT jsonb_agg(j) FROM top_contacts_json),
        '[]'::jsonb),
    'total_contacts', (SELECT COUNT(*) FROM per_contact),
    'last_touch_overall', GREATEST(
        (SELECT date FROM last_email),
        (SELECT date FROM last_calendar),
        (SELECT date FROM last_slack),
        (SELECT date FROM last_comm)),
    'last_touch_by_channel', jsonb_build_object(
        'email',            (SELECT to_jsonb(le) FROM last_email le),
        'calendar',         (SELECT to_jsonb(lc) FROM last_calendar lc),
        'slack',            (SELECT to_jsonb(ls) FROM last_slack ls),
        'dc_communication', (SELECT to_jsonb(lcm) FROM last_comm lcm))
);
$function$;
