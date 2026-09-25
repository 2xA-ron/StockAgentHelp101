"""
Celery background tasks for analysis and screening.
"""

from src.tasks.celery_app import celery_app
from src import StockAnalyzer
from src.db.database import SessionLocal
from src.db.models import AnalysisRecord
from src.execution.alert_manager import AlertManager
from src.results import Verdict


@celery_app.task(bind=True, max_retries=3)
def analyze_symbol_task(self, symbol: str):
    """Analyze a single symbol and persist the result."""
    analyzer = StockAnalyzer()
    try:
        result = analyzer.analyze_company(symbol)
    except Exception as exc:
        self.retry(countdown=60, exc=exc)
        return {"error": str(exc)}

    if not Verdict(result["recommendation"]).is_actionable:
        return {"symbol": symbol, "score": None, "recommendation": str(result["recommendation"].value), "error": result.get("error")}

    db = SessionLocal()
    try:
        record = AnalysisRecord(
            symbol=result["symbol"],
            company_name=result.get("company_name"),
            score=result.get("score"),
            recommendation=result.get("recommendation"),
            financial_data=result.get("financial_data"),
            linux_data=result.get("linux_data"),
        )
        db.add(record)
        db.commit()
    finally:
        db.close()

    alert = AlertManager()
    if result.get("recommendation") == "BUY":
        alert.send_buy_signal(symbol, result.get("score", 0))
    elif result.get("recommendation") == "SELL":
        alert.send_sell_signal(symbol, result.get("score", 0))

    return {"symbol": symbol, "score": result.get("score"), "recommendation": result.get("recommendation")}


@celery_app.task
def run_screening_task(symbols=None):
    """Screen a watchlist of symbols."""
    if symbols is None:
        symbols = ["NVDA", "INTC", "IBM", "MSFT", "GOOGL", "AMZN", "META", "TSLA"]
    results = []
    for symbol in symbols:
        results.append(analyze_symbol_task.delay(symbol))
    return {"screened": len(symbols), "task_ids": [r.id for r in results]}
