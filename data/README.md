# Local pipeline data

Run Dagster from the repository root to populate these directories.

| Directory | Contents |
| --- | --- |
| `bronze/`, `silver/`, `gold/` | Raw, transformed and promoted Parquet batches |
| `dead_letter/` | Quarantined rows and validation failures |
| `reports/`, `incidents/` | Quality summaries and incident records |
| `chroma/` | Search index built from local reports |

Only this guide belongs in Git. Keep original reports when you need to
reproduce an evaluation. To rebuild the index, open the Streamlit dashboard
and select **Rebuild knowledge base index**. This replaces the existing
index using the reports currently available on disk.
