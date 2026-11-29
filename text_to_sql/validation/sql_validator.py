"""AST-based SQL security and schema validator using sqlglot (DuckDB dialect, §6 F-004 & §16)."""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from data.schemas.loader import SchemaCatalog, load_catalog
from text_to_sql.config import TextToSQLSettings, t2s_settings

DISALLOWED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "read_parquet",
        "parquet_scan",
        "parquet_metadata",
        "parquet_schema",
        "read_csv",
        "read_csv_auto",
        "csv_scan",
        "read_json",
        "read_json_auto",
        "read_ndjson",
        "read_ndjson_auto",
        "json_scan",
        "read_text",
        "read_blob",
        "glob",
        "http_get",
        "httpfs",
        "getenv",
        "current_setting",
        "duckdb_settings",
        "duckdb_secrets",
        "duckdb_databases",
        "duckdb_extensions",
        "sqlite_scan",
        "postgres_scan",
        "mysql_scan",
        "iceberg_scan",
        "delta_scan",
    }
)

DISALLOWED_AST_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Drop,
    exp.Delete,
    exp.Update,
    exp.Insert,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Pragma,
    exp.Set,
    exp.Copy,
    exp.LoadData,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Use,
)

DISALLOWED_LEADING_KEYWORDS: frozenset[str] = frozenset(
    {
        "drop",
        "delete",
        "update",
        "insert",
        "alter",
        "create",
        "copy",
        "attach",
        "detach",
        "pragma",
        "install",
        "load",
        "export",
        "import",
        "call",
        "set",
        "vacuum",
        "checkpoint",
    }
)


@dataclass(frozen=True)
class SQLValidationResult:
    """Result of validating a candidate SQL query against security and schema rules."""

    is_valid: bool
    original_sql: str
    validated_sql: str | None = None
    errors: list[str] = field(default_factory=list)
    referenced_tables: list[str] = field(default_factory=list)
    referenced_columns: list[str] = field(default_factory=list)
    limit_applied: int | None = None


class SQLValidator:
    """Validates generated DuckDB SQL queries via AST inspection and catalog allowlists."""

    def __init__(
        self,
        catalog: SchemaCatalog | None = None,
        cfg: TextToSQLSettings = t2s_settings,
    ) -> None:
        self.catalog = catalog or load_catalog()
        self.cfg = cfg
        self.allowed_tables: set[str] = {
            t.lower() for t in self.catalog.allowlisted_table_names()
        }
        self.canonical_table_names: dict[str, str] = {
            t.lower(): t for t in self.catalog.allowlisted_table_names()
        }
        self.allowed_columns_by_table: dict[str, set[str]] = {
            tbl.lower(): {c.lower() for c in cols}
            for tbl, cols in self.catalog.allowlisted_columns_by_table().items()
        }
        self.canonical_column_names: dict[tuple[str, str], str] = {
            (tbl.lower(), c.lower()): f"{tbl}.{c}"
            for tbl, cols in self.catalog.allowlisted_columns_by_table().items()
            for c in cols
        }

    def validate(self, sql: str | None) -> SQLValidationResult:
        """Validate `sql` and return an SQLValidationResult with normalized/clamped SQL."""
        raw_sql = (sql or "").strip()
        if not raw_sql:
            return SQLValidationResult(
                is_valid=False,
                original_sql=raw_sql,
                errors=["SQL query is empty."],
            )

        errors: list[str] = []

        # Quick check for leading administrative keywords that sqlglot may parse as Command
        first_token = raw_sql.split(maxsplit=1)[0].rstrip(";").lower()
        if first_token in DISALLOWED_LEADING_KEYWORDS:
            return SQLValidationResult(
                is_valid=False,
                original_sql=raw_sql,
                errors=[
                    f"Disallowed SQL statement keyword '{first_token.upper()}'. "
                    "Only single read-only SELECT queries are permitted."
                ],
            )

        try:
            parsed_statements = sqlglot.parse(raw_sql, read="duckdb")
        except ParseError as exc:
            return SQLValidationResult(
                is_valid=False,
                original_sql=raw_sql,
                errors=[f"Malformed DuckDB SQL syntax: {exc}"],
            )

        non_empty_stmts = [stmt for stmt in parsed_statements if stmt is not None]
        if len(non_empty_stmts) != 1:
            return SQLValidationResult(
                is_valid=False,
                original_sql=raw_sql,
                errors=[
                    f"Expected exactly 1 SQL statement, found {len(non_empty_stmts)}. "
                    "Multiple statements are prohibited."
                ],
            )

        tree = non_empty_stmts[0]

        # 1. Verify root statement type is SELECT or SetOperation (UNION/INTERSECT/EXCEPT)
        if not isinstance(tree, (exp.Select, exp.SetOperation)):
            return SQLValidationResult(
                is_valid=False,
                original_sql=raw_sql,
                errors=[
                    f"Disallowed statement type '{type(tree).__name__}'. "
                    "Only SELECT or WITH ... SELECT queries are allowed."
                ],
            )

        # 2. Check for any disallowed AST node types anywhere in the tree
        for bad_node in tree.find_all(*DISALLOWED_AST_TYPES):
            errors.append(
                f"Disallowed SQL operation '{type(bad_node).__name__}' detected."
            )

        # 3. Check for disallowed file/network/system functions
        for func_node in tree.find_all(exp.Func):
            if isinstance(func_node, exp.Anonymous):
                func_name = func_node.name.lower()
            else:
                func_name = func_node.sql_name().lower()
            if func_name in DISALLOWED_FUNCTIONS:
                errors.append(
                    f"Disallowed function '{func_name}()' is prohibited by security policy."
                )

        # 4. Collect CTE definitions and their projected column aliases
        cte_names: set[str] = set()
        cte_columns: dict[str, set[str]] = {}
        for cte in tree.find_all(exp.CTE):
            cte_alias = cte.alias_or_name.lower()
            if cte_alias:
                cte_names.add(cte_alias)
                cte_query = cte.this
                proj_cols: set[str] = set()
                if isinstance(cte_query, exp.Select):
                    for sel_expr in cte_query.expressions:
                        alias_name = sel_expr.alias_or_name.lower()
                        if alias_name:
                            proj_cols.add(alias_name)
                cte_columns[cte_alias] = proj_cols

        # 5. Inspect all table references and build alias -> table mapping
        alias_to_table: dict[str, str] = {}
        referenced_physical_tables: list[str] = []

        for tbl_node in tree.find_all(exp.Table):
            tbl_name_raw = tbl_node.name
            if not tbl_name_raw:
                continue
            tbl_lower = tbl_name_raw.lower()

            # Check if the table reference is actually a file path or disallowed function name
            if tbl_lower in DISALLOWED_FUNCTIONS or "." in tbl_lower or "/" in tbl_lower:
                errors.append(
                    f"Disallowed external table or file reference '{tbl_name_raw}'."
                )
                continue

            db_qualifier = tbl_node.db.lower() if tbl_node.db else ""
            cat_qualifier = tbl_node.catalog.lower() if tbl_node.catalog else ""
            if cat_qualifier or (db_qualifier and db_qualifier != "main"):
                errors.append(
                    f"External schema/catalog qualifier on table '{tbl_node.sql()}' is prohibited."
                )
                continue

            alias_lower = tbl_node.alias.lower() if tbl_node.alias else tbl_lower

            if tbl_lower in cte_names:
                alias_to_table[alias_lower] = f"cte:{tbl_lower}"
                alias_to_table[tbl_lower] = f"cte:{tbl_lower}"
                continue

            if tbl_lower not in self.allowed_tables:
                errors.append(
                    f"Table '{tbl_name_raw}' is not in the allowlisted schema catalog."
                )
                continue

            canonical_tbl = self.canonical_table_names[tbl_lower]
            if canonical_tbl not in referenced_physical_tables:
                referenced_physical_tables.append(canonical_tbl)

            alias_to_table[alias_lower] = tbl_lower
            alias_to_table[tbl_lower] = tbl_lower

        if not referenced_physical_tables and not errors:
            errors.append("Query must reference at least one allowlisted analytical table.")

        # 6. Collect all SELECT output aliases so GROUP BY / ORDER BY / HAVING aliases pass
        select_output_aliases: set[str] = set()
        for select_node in tree.find_all(exp.Select):
            for proj in select_node.expressions:
                if isinstance(proj, exp.Alias) and proj.alias:
                    select_output_aliases.add(proj.alias.lower())

        # 7. Validate all column references against the catalog allowlist
        referenced_canonical_cols: list[str] = []
        physical_tables_lower = [t.lower() for t in referenced_physical_tables]

        for col_node in tree.find_all(exp.Column):
            col_name_raw = col_node.name
            if not col_name_raw or col_name_raw == "*":
                continue
            col_lower = col_name_raw.lower()
            qualifier_raw = col_node.table
            qualifier_lower = qualifier_raw.lower() if qualifier_raw else ""

            if qualifier_lower:
                if qualifier_lower not in alias_to_table:
                    errors.append(
                        f"Unknown table or alias '{qualifier_raw}' on column "
                        f"'{qualifier_raw}.{col_name_raw}'."
                    )
                    continue

                mapped_target = alias_to_table[qualifier_lower]
                if mapped_target.startswith("cte:"):
                    cte_key = mapped_target.split(":", 1)[1]
                    known_cte_cols = cte_columns.get(cte_key, set())
                    if known_cte_cols and col_lower not in known_cte_cols:
                        errors.append(
                            f"Column '{col_name_raw}' is not projected by CTE '{cte_key}'."
                        )
                    continue

                if col_lower not in self.allowed_columns_by_table.get(mapped_target, set()):
                    canonical_tbl = self.canonical_table_names[mapped_target]
                    errors.append(
                        f"Column '{col_name_raw}' does not exist on table '{canonical_tbl}'."
                    )
                    continue

                canonical_col = self.canonical_column_names[(mapped_target, col_lower)]
                if canonical_col not in referenced_canonical_cols:
                    referenced_canonical_cols.append(canonical_col)
            else:
                # Unqualified column: check if it matches any referenced physical table,
                # any CTE projection, or any SELECT output alias.
                matched_tables = [
                    tbl_l
                    for tbl_l in physical_tables_lower
                    if col_lower in self.allowed_columns_by_table.get(tbl_l, set())
                ]
                in_cte = any(col_lower in cols for cols in cte_columns.values())
                in_select_alias = col_lower in select_output_aliases

                if matched_tables:
                    canonical_col = self.canonical_column_names[(matched_tables[0], col_lower)]
                    if canonical_col not in referenced_canonical_cols:
                        referenced_canonical_cols.append(canonical_col)
                elif not in_cte and not in_select_alias:
                    tables_list = ", ".join(referenced_physical_tables) or "none"
                    errors.append(
                        f"Column '{col_name_raw}' does not exist in referenced tables "
                        f"[{tables_list}]."
                    )

        # 8. Join complexity and cartesian join check
        joins = list(tree.find_all(exp.Join))
        if len(joins) > self.cfg.max_joins:
            errors.append(
                f"Query contains {len(joins)} JOINs, exceeding the maximum allowed "
                f"limit of {self.cfg.max_joins}."
            )

        for join_node in joins:
            join_kind = (join_node.kind or "").upper()
            join_side = (join_node.side or "").upper()
            has_on = join_node.args.get("on") is not None
            has_using = join_node.args.get("using") is not None
            if join_kind == "CROSS" or join_side == "CROSS" or (not has_on and not has_using):
                errors.append(
                    "Cartesian or unconditional JOIN (CROSS JOIN / missing ON or USING clause) "
                    "is prohibited."
                )

        if errors:
            return SQLValidationResult(
                is_valid=False,
                original_sql=raw_sql,
                errors=errors,
                referenced_tables=referenced_physical_tables,
                referenced_columns=referenced_canonical_cols,
            )

        # 9. Enforce or clamp row LIMIT on top-level query
        max_limit = self.cfg.max_row_limit
        applied_limit = max_limit
        existing_limit_node = tree.args.get("limit")

        if isinstance(existing_limit_node, exp.Limit) and existing_limit_node.expression:
            limit_expr = existing_limit_node.expression
            if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
                parsed_limit = int(limit_expr.name)
                if 0 < parsed_limit <= max_limit:
                    applied_limit = parsed_limit
                else:
                    tree = tree.limit(max_limit)
                    applied_limit = max_limit
            else:
                tree = tree.limit(max_limit)
                applied_limit = max_limit
        else:
            tree = tree.limit(max_limit)
            applied_limit = max_limit

        validated_sql = tree.sql(dialect="duckdb")
        return SQLValidationResult(
            is_valid=True,
            original_sql=raw_sql,
            validated_sql=validated_sql,
            errors=[],
            referenced_tables=referenced_physical_tables,
            referenced_columns=referenced_canonical_cols,
            limit_applied=applied_limit,
        )
