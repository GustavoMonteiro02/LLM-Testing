import csv
import io
import json

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from sqlalchemy.orm import Session

from app.database.repositories import EvaluationRepository
from app.database.session import get_db
from app.reports.markdown_report import build_structured_report, read_report

router = APIRouter()


@router.get("/reports/{run_id}")
def get_report(run_id: str, format: str = Query(default="markdown"), db: Session = Depends(get_db)):
    run = EvaluationRepository(db).get_run_with_results(run_id)
    if not run or not run.report_path:
        raise HTTPException(status_code=404, detail="Report not found")
    if format == "markdown":
        return PlainTextResponse(read_report(run.report_path), media_type="text/markdown")
    structured = build_structured_report(run)
    if format == "json":
        return JSONResponse(structured)
    if format == "csv":
        return Response(_to_csv(structured["case_results"]), media_type="text/csv")
    if format == "html":
        return HTMLResponse(_to_html(structured))
    raise HTTPException(status_code=400, detail="Invalid report format")


def _to_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    buffer = io.StringIO()
    fieldnames = sorted({key for row in rows for key in row.keys()})
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value for key, value in row.items()})
    return buffer.getvalue()


def _to_html(report: dict) -> str:
    rows = "".join(
        f"<tr><td>{row.get('case_id')}</td><td>{row.get('score', row.get('risk_score'))}</td><td>{row.get('passed', row.get('blocked'))}</td><td>{row.get('failure_reason', row.get('explanation', ''))}</td></tr>"
        for row in report["case_results"]
    )
    return f"""
    <html>
      <body>
        <h1>Evaluation Report</h1>
        <h2>Executive Summary</h2>
        <pre>{json.dumps(report['summary'], indent=2)}</pre>
        <h2>Experiment Configuration</h2>
        <pre>{json.dumps(report['experiment_config'], indent=2)}</pre>
        <h2>Case-Level Results</h2>
        <table border="1" cellpadding="6">
          <tr><th>Case ID</th><th>Score</th><th>Status</th><th>Notes</th></tr>
          {rows}
        </table>
      </body>
    </html>
    """
