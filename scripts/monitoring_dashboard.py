import html
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
METRICS_PATH = BASE_DIR / "reports" / "model_metrics.json"
DRIFT_PATH = BASE_DIR / "reports" / "drift_report.json"
OUTPUT_PATH = BASE_DIR / "reports" / "monitoring_dashboard.html"
LIVE_URL = "https://student-success-prediction-system-33pg.onrender.com"


def percent(value):
    return str(round(float(value) * 100, 2)) + "%"


def status_class(status):
    return {
        "stable": "stable",
        "watch": "watch",
        "drift_alert": "alert",
    }.get(status, "watch")


def feature_rows(comparison):
    rows = []
    for row in comparison["features"]:
        width = min(100, float(row["psi"]) / 0.25 * 100)
        rows.append(
            "<tr>"
            + "<td>" + html.escape(row["feature"]) + "</td>"
            + "<td>" + str(row["reference"]) + "</td>"
            + "<td>" + str(row["current"]) + "</td>"
            + "<td>" + str(row["psi"]) + "</td>"
            + "<td><div class='bar'><span class='"
            + status_class(row["status"])
            + "' style='width:" + str(round(width, 1)) + "%'></span></div></td>"
            + "<td><span class='badge " + status_class(row["status"]) + "'>"
            + html.escape(row["status"].replace("_", " ")) + "</span></td>"
            + "</tr>"
        )
    return "\n".join(rows)


def comparison_section(comparison):
    predictions = comparison["current_predictions"]
    alerts = ", ".join(comparison["alert_features"]) or "none"
    watch = ", ".join(comparison["watch_features"]) or "none"
    return """
    <section class="card">
      <h2>__LABEL__</h2>
      <div class="grid">
        <div class="metric"><span>Overall status</span><strong class="__STATUS_CLASS__">__STATUS__</strong></div>
        <div class="metric"><span>Maximum PSI</span><strong>__MAX_PSI__</strong></div>
        <div class="metric"><span>Current rows</span><strong>__ROWS__</strong></div>
        <div class="metric"><span>Missing inputs</span><strong>__MISSING__</strong></div>
        <div class="metric"><span>Average success probability</span><strong>__AVG__</strong></div>
        <div class="metric"><span>Need-support rate</span><strong>__NEED__</strong></div>
        <div class="metric"><span>High-risk rate</span><strong>__HIGH__</strong></div>
      </div>
      <p><strong>Alert features:</strong> __ALERTS__</p>
      <p><strong>Watch features:</strong> __WATCH__</p>
      <div class="table-wrap">
      <table>
        <thead><tr><th>Feature</th><th>Reference</th><th>Current</th><th>PSI</th><th>PSI bar</th><th>Status</th></tr></thead>
        <tbody>__ROWS_HTML__</tbody>
      </table>
      </div>
    </section>
    """.replace("__LABEL__", html.escape(comparison["label"])) \
       .replace("__STATUS_CLASS__", status_class(comparison["overall_status"])) \
       .replace("__STATUS__", html.escape(comparison["overall_status"].replace("_", " "))) \
       .replace("__MAX_PSI__", str(comparison["max_psi"])) \
       .replace("__ROWS__", str(comparison["current_rows"])) \
       .replace("__MISSING__", str(comparison["missing_values_current"])) \
       .replace("__AVG__", percent(predictions["average_success_probability"])) \
       .replace("__NEED__", percent(predictions["need_support_rate"])) \
       .replace("__HIGH__", percent(predictions["high_risk_rate"])) \
       .replace("__ALERTS__", html.escape(alerts)) \
       .replace("__WATCH__", html.escape(watch)) \
       .replace("__ROWS_HTML__", feature_rows(comparison))


def main():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    drift = json.loads(DRIFT_PATH.read_text(encoding="utf-8"))
    selected = metrics["results"][metrics["selected_model"]]

    sections = "\n".join(
        comparison_section(comparison) for comparison in drift["comparisons"]
    )
    actions = "\n".join(
        "<li>" + html.escape(action) + "</li>"
        for action in drift["monitoring_actions"]
    )

    page = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student Success Prediction System - Monitoring Dashboard</title>
<style>
  body { font-family: Arial, sans-serif; margin: 0; background: #eef4fb; color: #17233b; }
  header { background: linear-gradient(135deg, #174ea6, #0b7a75); color: white; padding: 34px 24px; }
  header h1 { margin: 0 0 8px; font-size: 34px; }
  header p { margin: 0; max-width: 900px; line-height: 1.55; }
  main { max-width: 1120px; margin: 24px auto; padding: 0 18px 36px; }
  .card { background: white; border-radius: 18px; padding: 24px; margin: 20px 0; box-shadow: 0 8px 28px rgba(20,40,80,.12); }
  h2 { color: #174ea6; margin-top: 0; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; }
  .metric { background: #f4f7fb; border: 1px solid #dbe5f2; border-radius: 14px; padding: 16px; }
  .metric span { display: block; color: #5b6b82; font-size: 14px; margin-bottom: 7px; }
  .metric strong { font-size: 25px; }
  .stable { color: #137333; }
  .watch { color: #b06000; }
  .alert { color: #b3261e; }
  .badge { border-radius: 999px; padding: 4px 10px; background: #eef3ff; font-weight: bold; white-space: nowrap; }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; min-width: 760px; }
  th, td { padding: 10px; border-bottom: 1px solid #e5eaf2; text-align: left; }
  th { background: #174ea6; color: white; }
  .bar { width: 150px; height: 12px; background: #e5eaf2; border-radius: 999px; overflow: hidden; }
  .bar span { display: block; height: 100%; }
  .bar .stable { background: #22a35a; }
  .bar .watch { background: #f59e0b; }
  .bar .alert { background: #d93025; }
  a { color: #174ea6; font-weight: bold; }
  .note { border-left: 6px solid #0b7a75; background: #eaf7f5; padding: 15px 18px; border-radius: 12px; line-height: 1.55; }
  li { margin: 8px 0; line-height: 1.5; }
</style>
</head>
<body>
<header>
  <h1>Student Success Prediction System</h1>
  <p>Monitoring dashboard for the AI Model Deployment capstone. The system flags students who may need early academic support. A human always makes the final decision, and predictions must never be used to punish a student.</p>
</header>
<main>
  <section class="card">
    <h2>Live deployment</h2>
    <p><a href="__LIVE_URL__">Live service</a> |
       <a href="__LIVE_URL__/docs">API documentation</a> |
       <a href="__LIVE_URL__/health">Health check</a> |
       <a href="__LIVE_URL__/model-info">Model information</a> |
       <a href="__LIVE_URL__/metrics">Prediction metrics</a></p>
    <p class="note">Deployment route: GitHub push, GitHub Actions CI, Docker build, Render auto-deploy. The free Render instance may sleep after inactivity, so open the health check before a demo and wait for it to wake.</p>
  </section>

  <section class="card">
    <h2>Model performance</h2>
    <div class="grid">
      <div class="metric"><span>Selected model</span><strong>__MODEL__</strong></div>
      <div class="metric"><span>Accuracy</span><strong>__ACCURACY__</strong></div>
      <div class="metric"><span>ROC-AUC</span><strong>__ROC__</strong></div>
      <div class="metric"><span>Need-support recall</span><strong>__RECALL__</strong></div>
      <div class="metric"><span>Need-support F1</span><strong>__F1__</strong></div>
      <div class="metric"><span>Training rows</span><strong>__TRAIN__</strong></div>
      <div class="metric"><span>Testing rows</span><strong>__TEST__</strong></div>
    </div>
    <p>Confusion matrix: <strong>__CONFUSION__</strong>. The model found 23 of 26 students who needed support in the held-out test data.</p>
  </section>

  <section class="card">
    <h2>Drift thresholds</h2>
    <p><span class="badge stable">stable</span> PSI below 0.10 &nbsp;
       <span class="badge watch">watch</span> PSI 0.10 to 0.25 &nbsp;
       <span class="badge alert">drift alert</span> PSI above 0.25</p>
    <p>PSI means Population Stability Index. It compares the distribution of each current input with the training reference distribution.</p>
  </section>

  __SECTIONS__

  <section class="card">
    <h2>Monitoring actions</h2>
    <ul>__ACTIONS__</ul>
  </section>
</main>
</body>
</html>
"""

    page = page.replace("__LIVE_URL__", LIVE_URL) \
        .replace("__MODEL__", html.escape(metrics["selected_model"].replace("_", " ").title())) \
        .replace("__ACCURACY__", percent(selected["accuracy"])) \
        .replace("__ROC__", str(round(float(selected["roc_auc"]), 4))) \
        .replace("__RECALL__", percent(selected["need_support_recall"])) \
        .replace("__F1__", str(round(float(selected["need_support_f1"]), 4))) \
        .replace("__TRAIN__", str(metrics["training_rows"])) \
        .replace("__TEST__", str(metrics["testing_rows"])) \
        .replace("__CONFUSION__", html.escape(str(selected["confusion_matrix"]))) \
        .replace("__SECTIONS__", sections) \
        .replace("__ACTIONS__", actions)

    OUTPUT_PATH.write_text(page, encoding="utf-8")
    print("Monitoring dashboard created:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
