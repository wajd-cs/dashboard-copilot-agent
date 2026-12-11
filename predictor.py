"""Predictive model tab for Dashboard Co-pilot Agent.

A guided, five-step flow that works on any uploaded file:
1. the question (target), 2. the features, 3. training,
4. the result in plain language, 5. using the model (live what-if, probability map, AI explanation).
Baseline + Decision Tree + Logistic/Linear Regression, scored on a 25% test set.
The whole tab is a Streamlit fragment, so clicks here only rerun this tab.
"""

import html
import re
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_graphviz

MAX_CLASSES = 10          # more classes than this is not a simple classification
MAX_TEXT_LEVELS = 50      # text columns with more values than this are skipped
MAX_SLIDER_VALUES = 60    # numeric columns with fewer distinct values get a slider
MAX_MAP_VALUES = 30       # most values shown on one axis of the probability map
LEAK_CORR = 0.9           # a feature this correlated with a numeric target may be leakage
TOO_GOOD = 0.98           # a test score above this is suspicious
COLORS = ["#1D4ED8", "#3B82F6", "#93C5FD"]
BLUES = ["#0B1220", "#1E3A8A", "#2563EB", "#60A5FA", "#BFDBFE"]
WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

LABELS = {
    "ar": {
        "tab_dashboard": "لوحة التحليل",
        "tab_predict": "النموذج التنبؤي",
        "header": "النموذج التنبؤي",
        "intro": "ابنِ نموذج يتنبأ من بياناتك في خمس خطوات، بدون كود. يعمل على البيانات بعد الفلاتر: {rows} صف.",
        "steps": ["السؤال", "الخصائص", "التدريب", "النتيجة", "الاستخدام"],
        "step": "الخطوة",
        "s1": "وش تبي تتنبأ فيه؟",
        "target": "عمود الهدف",
        "pick": "اختر عمود",
        "mode": "نوع السؤال",
        "mode_thr": "نعم أو لا (تصنيف)",
        "mode_reg": "رقم (انحدار)",
        "threshold": "الحد",
        "q_thr": "سؤالك: هل سيكون <b>{col}</b> أكبر من أو يساوي <b>{thr}</b>؟",
        "q_cls": "سؤالك: وش ستكون قيمة <b>{col}</b>؟",
        "q_reg": "سؤالك: كم ستكون قيمة <b>{col}</b>؟",
        "yes": "نعم",
        "no": "لا",
        "too_many_classes": "عمود الهدف فيه {n} فئة، وهذا كثير لنموذج بسيط. اختر عمود ثاني.",
        "one_class": "عمود الهدف فيه قيمة وحدة بس، فما فيه شيء نتنبأ فيه.",
        "s2": "وش المعلومات اللي يعتمد عليها؟",
        "s2_help": "اختر أعمدة تكون معروفة قبل وقوع النتيجة.",
        "col_pick": "اختيار",
        "col_name": "العمود",
        "col_status": "الحالة",
        "col_reason": "السبب",
        "ok": "مناسب",
        "ok_reason": "ما فيه مؤشر تسرب",
        "leak": "احتمال تسرب",
        "leak_reason": "مرتبط بالهدف بقوة ({c})",
        "skipped": "مستبعد تلقائياً: {cols}",
        "why_date": "تاريخ",
        "why_id": "معرّف",
        "why_text": "قيم نصية كثيرة",
        "why_const": "قيمة وحدة",
        "as_cat": "أعمدة رقمية أعاملها كفئات (مثل الساعة أو الشهر)",
        "s3": "درّب النموذج",
        "train": "درّب النموذج",
        "train_note": "يقسم البيانات 75% تدريب و 25% اختبار، ويبني خط أساس ونموذجين.",
        "need_features": "اختر عمود واحد على الأقل من الجدول.",
        "changed": "غيّرت الإعدادات، اضغط درّب النموذج مرة ثانية.",
        "too_few": "البيانات قليلة جداً للتقسيم (أقل من 20 صف).",
        "training": "جاري التدريب...",
        "st_prep": "تجهيز X و y وتحويل النصوص لأعمدة 0 و 1",
        "st_split": "تقسيم البيانات: {train} صف للتدريب و {test} للاختبار",
        "st_base": "بناء خط الأساس",
        "st_tree": "تدريب شجرة القرار",
        "st_second": "تدريب {model}",
        "st_compare": "المقارنة على بيانات الاختبار فقط",
        "st_done": "اكتمل التدريب",
        "toast": "النموذج جاهز",
        "split": "التدريب: {train} صف · الاختبار: {test} صف",
        "s4": "النتيجة",
        "sent_cls": "أفضل نموذج هو <em>{model}</em>: يصيب <em>{acc}</em> من المرات، مقابل <em>{base}</em> بالتخمين.",
        "sent_reg": "أفضل نموذج هو <em>{model}</em>: متوسط خطئه <em>{mae}</em>، مقابل <em>{base}</em> بالتخمين.",
        "acc_t": "الدقة Accuracy",
        "acc_s": "صح في {n} من كل 10",
        "prec_s": "لما يقول {pos}، يصدق {n} من 10",
        "rec_s": "يلتقط {n} من كل 10 حالات {pos}",
        "avg_s": "متوسط موزون لكل الفئات",
        "mae_t": "متوسط الخطأ MAE",
        "mae_s": "الفرق المتوقع عن القيمة الحقيقية",
        "r2_s": "يفسر {p} من التغير في الهدف",
        "base_t": "خط الأساس",
        "base_s": "التخمين بدون نموذج",
        "no_beat": "ما تجاوز أي نموذج خط الأساس بوضوح، فالخصائص المختارة ما تفسر الهدف.",
        "too_good": "النتيجة أجمل من اللازم ({score}). غالباً فيه تسرب بيانات، راجع الخصائص.",
        "importance": "أهم الخصائص",
        "compare": "مقارنة النماذج",
        "cm": "أين يخطئ النموذج؟",
        "actual": "الواقع",
        "predicted": "التوقع",
        "rules": "شجرة القرار",
        "rules_note_plain": "اقرأها من فوق: كل مربع سؤال، السهم اليسار = نعم واليمين = لا.",
        "rules_note": "اقرأها من فوق: كل مربع سؤال، السهم اليسار = نعم واليمين = لا، والمربعات الزرقاء الغامقة نتيجتها {pos}.",
        "s5": "استخدم النموذج",
        "live": "غيّر القيم وشوف التوقع يتغير مباشرة.",
        "pred_value": "التوقع",
        "pred_class": "التوقع: <b>{value}</b>",
        "proba_of": "احتمال {pos}",
        "map": "خريطة الاحتمال",
        "map_reg": "خريطة التوقع",
        "map_note": "كل خانة توقع النموذج لهذا المزيج، وباقي القيم ثابتة على اختياراتك فوق.",
        "map_x": "المحور الأفقي",
        "map_y": "المحور العمودي",
        "risk_dl": "تحميل قائمة العمل CSV",
        "explain": "اشرح النتيجة بلغة العمل",
        "explaining": "Gemini يكتب الشرح...",
        "limits": "حدود النموذج: الارتباط ليس سببية، والنتيجة على هذي البيانات فقط، والتقسيم عشوائي.",
        "model_base": "خط الأساس",
        "model_tree": "شجرة القرار",
        "model_logit": "الانحدار اللوجستي",
        "model_linear": "الانحدار الخطي",
    },
    "en": {
        "tab_dashboard": "Dashboard",
        "tab_predict": "Predictive Model",
        "header": "Predictive Model",
        "intro": "Build a model that predicts from your data in five steps, no code needed. Runs on the filtered data: {rows} rows.",
        "steps": ["Question", "Features", "Training", "Result", "Use"],
        "step": "Step",
        "s1": "What do you want to predict?",
        "target": "Target column",
        "pick": "Pick a column",
        "mode": "Question type",
        "mode_thr": "Yes / No (classification)",
        "mode_reg": "A number (regression)",
        "threshold": "Threshold",
        "q_thr": "Your question: will <b>{col}</b> be greater than or equal to <b>{thr}</b>?",
        "q_cls": "Your question: what will <b>{col}</b> be?",
        "q_reg": "Your question: how much will <b>{col}</b> be?",
        "yes": "Yes",
        "no": "No",
        "too_many_classes": "The target has {n} classes, too many for a simple model. Pick another column.",
        "one_class": "The target has a single value, so there is nothing to predict.",
        "s2": "Which information should it use?",
        "s2_help": "Pick columns that are known before the outcome happens.",
        "col_pick": "Use",
        "col_name": "Column",
        "col_status": "Status",
        "col_reason": "Reason",
        "ok": "Suitable",
        "ok_reason": "No sign of leakage",
        "leak": "Possible leakage",
        "leak_reason": "Strongly correlated with the target ({c})",
        "skipped": "Skipped automatically: {cols}",
        "why_date": "date",
        "why_id": "ID",
        "why_text": "too many text values",
        "why_const": "single value",
        "as_cat": "Numeric columns to treat as categories (e.g. hour or month)",
        "s3": "Train the model",
        "train": "Train the model",
        "train_note": "Splits the data 75% training / 25% test and builds a baseline and two models.",
        "need_features": "Pick at least one column from the table.",
        "changed": "Settings changed, press Train the model again.",
        "too_few": "Too few rows to split (fewer than 20).",
        "training": "Training...",
        "st_prep": "Preparing X and y and turning text into 0/1 columns",
        "st_split": "Splitting the data: {train} rows for training and {test} for testing",
        "st_base": "Building the baseline",
        "st_tree": "Training the decision tree",
        "st_second": "Training {model}",
        "st_compare": "Comparing on the test set only",
        "st_done": "Training complete",
        "toast": "The model is ready",
        "split": "Training: {train} rows · Test: {test} rows",
        "s4": "Result",
        "sent_cls": "The best model is <em>{model}</em>: right <em>{acc}</em> of the time, versus <em>{base}</em> by guessing.",
        "sent_reg": "The best model is <em>{model}</em>: average error <em>{mae}</em>, versus <em>{base}</em> by guessing.",
        "acc_t": "Accuracy",
        "acc_s": "Right in {n} out of 10",
        "prec_s": "When it says {pos}, it is right {n} out of 10",
        "rec_s": "Catches {n} out of 10 {pos} cases",
        "avg_s": "Weighted average over all classes",
        "mae_t": "Mean absolute error",
        "mae_s": "Expected gap from the real value",
        "r2_s": "Explains {p} of the variation in the target",
        "base_t": "Baseline",
        "base_s": "Guessing without a model",
        "no_beat": "No model clearly beats the baseline, so the chosen features don't explain the target.",
        "too_good": "The score looks too good ({score}). This usually means data leakage, review the features.",
        "importance": "Most important features",
        "compare": "Model comparison",
        "cm": "Where does the model go wrong?",
        "actual": "Actual",
        "predicted": "Predicted",
        "rules": "Decision tree",
        "rules_note_plain": "Read it from the top: each box is a question, left = yes and right = no.",
        "rules_note": "Read it from the top: each box is a question, left = yes and right = no, and the dark blue boxes end in {pos}.",
        "s5": "Use the model",
        "live": "Change the values and watch the prediction update instantly.",
        "pred_value": "Prediction",
        "pred_class": "Prediction: <b>{value}</b>",
        "proba_of": "Probability of {pos}",
        "map": "Probability map",
        "map_reg": "Prediction map",
        "map_note": "Each cell is the model's prediction for that combination; other values stay at your choices above.",
        "map_x": "Horizontal axis",
        "map_y": "Vertical axis",
        "risk_dl": "Download the action list (CSV)",
        "explain": "Explain the result in business terms",
        "explaining": "Gemini is writing the explanation...",
        "limits": "Model limits: correlation is not causation, results hold for this data only, and the split is random.",
        "model_base": "Baseline",
        "model_tree": "Decision Tree",
        "model_logit": "Logistic Regression",
        "model_linear": "Linear Regression",
    },
}

CSS = """
<style>
@keyframes pmUp { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: none; } }
@keyframes pmGrow { from { width: 0; } }
@keyframes pmPulse {
    0% { box-shadow: 0 0 0 0 rgba(59, 130, 246, .6); }
    70% { box-shadow: 0 0 0 10px rgba(59, 130, 246, 0); }
    100% { box-shadow: 0 0 0 0 rgba(59, 130, 246, 0); }
}
@keyframes pmGlow {
    0%, 100% { border-color: rgba(59, 130, 246, .35); }
    50% { border-color: rgba(96, 165, 250, .95); }
}
[class*="st-key-pm_card"] { animation: pmUp .6s cubic-bezier(.16, 1, .3, 1) both;
    transition: border-color .25s ease, box-shadow .25s ease; }
[class*="st-key-pm_card"]:hover { box-shadow: 0 10px 30px -12px rgba(59, 130, 246, .35); }
.pm-steps { display: flex; gap: 10px; margin: 6px 0 18px; flex-wrap: wrap; }
.pm-step { flex: 1; min-width: 110px; display: flex; align-items: center; gap: 10px;
    padding: 10px 12px; border-radius: 10px; color: #94a3b8; transition: all .4s ease;
    background: rgba(15, 23, 42, .6); border: 1px solid rgba(100, 116, 139, .3); }
.pm-step b { width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center;
    background: #1f2937; color: #cbd5e1; font-size: .85rem; flex: none; transition: all .4s ease; }
.pm-step.done { color: #e2e8f0; border-color: rgba(59, 130, 246, .5); }
.pm-step.done b { background: #2563eb; color: #fff; }
.pm-step.now { color: #e2e8f0; border-color: rgba(59, 130, 246, .8); }
.pm-step.now b { background: #1d4ed8; color: #fff; animation: pmPulse 1.6s infinite; }
.pm-h { font-size: 1.15rem; font-weight: 700; margin: 2px 0 10px; }
.pm-h span { color: #60a5fa; margin-inline-end: 8px; }
.pm-box { margin-top: 6px; padding: 12px 14px; border-radius: 10px; animation: pmUp .45s ease both;
    background: rgba(37, 99, 235, .12); border: 1px solid rgba(59, 130, 246, .35); }
.pm-box small { display: block; color: #94a3b8; margin-top: 4px; }
.pm-box.hot { background: rgba(37, 99, 235, .22); animation: pmUp .45s ease both, pmGlow 2s ease-in-out infinite; }
.pm-big { font-size: 1.3rem; line-height: 1.7; margin: 4px 0 14px; animation: pmUp .6s ease both; }
.pm-big em { font-style: normal; color: #60a5fa; font-weight: 700; }
.pm-bar { height: 6px; border-radius: 4px; background: rgba(148, 163, 184, .2); margin-top: 10px; overflow: hidden; }
.pm-bar i { display: block; height: 100%; border-radius: 4px;
    background: linear-gradient(90deg, #2563eb, #38bdf8); animation: pmGrow 1.3s cubic-bezier(.16, 1, .3, 1) both; }
</style>
"""


def pl(key):
    """Label in the current app language."""
    return LABELS[st.session_state.get("lang", "en")][key]


def is_id_like(col):
    return "id" in re.split(r"[\W_]+", str(col).lower())


def skip_reason(series, col):
    """Why a column can't be a feature, or None if it can."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pl("why_date")
    if is_id_like(col):
        return pl("why_id")
    if series.nunique() <= 1:
        return pl("why_const")
    if not pd.api.types.is_numeric_dtype(series) and series.nunique() > MAX_TEXT_LEVELS:
        return pl("why_text")
    return None


def feature_table(df, target):
    """One row per usable column with its status, plus the skipped columns."""
    rows, skipped = [], []
    numeric_target = pd.api.types.is_numeric_dtype(df[target])
    for col in df.columns:
        if col == target:
            continue
        why = skip_reason(df[col], col)
        if why:
            skipped.append(f"{col} ({why})")
            continue
        status, reason = pl("ok"), pl("ok_reason")
        if numeric_target and pd.api.types.is_numeric_dtype(df[col]):
            corr = abs(df[col].corr(df[target]))
            if pd.notna(corr) and corr >= LEAK_CORR:
                status, reason = pl("leak"), pl("leak_reason").format(c=f"{corr:.2f}")
        rows.append({pl("col_pick"): False, pl("col_name"): str(col),
                     pl("col_status"): status, pl("col_reason"): reason})
    return pd.DataFrame(rows), skipped


def encode(frame, as_category, columns=None):
    """Same encoding for training data and for new rows: text -> 0/1 columns."""
    frame = frame.copy()
    for col in as_category:
        frame[col] = frame[col].astype(str)
    encoded = pd.get_dummies(frame, dummy_na=False).astype(float)
    if columns is not None:
        encoded = encoded.reindex(columns=columns, fill_value=0)
    return encoded


def build_xy(df, target, features, as_category, threshold=None):
    """Turn the chosen columns into a numeric X and a target y."""
    data = df[features + [target]].dropna(subset=[target]).copy()
    y = (data[target] >= threshold).astype(int) if threshold is not None else data[target]
    X = data[features].copy()
    numeric = [c for c in X.select_dtypes(include="number").columns if c not in as_category]
    X[numeric] = X[numeric].fillna(X[numeric].median())
    return encode(X, as_category), y


def positive_label(y):
    """The class we care about: 1 for 0/1 targets, otherwise the rarest class."""
    if set(y.unique()) <= {0, 1}:
        return 1
    return y.value_counts().idxmin()


@st.cache_data(show_spinner=False)
def train_models(X, y, task):
    """Split 75/25, train baseline + two models, score them on the test set only."""
    stratify = y if task == "classification" and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=stratify)

    if task == "classification":
        models = {
            "model_base": DummyClassifier(strategy="most_frequent"),
            "model_tree": DecisionTreeClassifier(max_depth=3, random_state=42),
            "model_logit": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        }
    else:
        models = {
            "model_base": DummyRegressor(strategy="mean"),
            "model_tree": DecisionTreeRegressor(max_depth=3, random_state=42),
            "model_linear": LinearRegression(),
        }

    binary = task == "classification" and y.nunique() == 2
    pos = positive_label(y) if task == "classification" else None
    rows = []
    for key, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        if task == "classification":
            avg = dict(pos_label=pos, average="binary") if binary else dict(average="weighted")
            row = {"key": key,
                   "Accuracy": accuracy_score(y_test, pred),
                   "Precision": precision_score(y_test, pred, zero_division=0, **avg),
                   "Recall": recall_score(y_test, pred, zero_division=0, **avg),
                   "F1": f1_score(y_test, pred, zero_division=0, **avg)}
            if binary:
                col = list(model.classes_).index(pos)
                row["AUC"] = roc_auc_score(y_test == pos, model.predict_proba(X_test)[:, col])
        else:
            row = {"key": key, "MAE": mean_absolute_error(y_test, pred), "R2": r2_score(y_test, pred)}
        rows.append(row)

    results = pd.DataFrame(rows)
    others = results[results["key"] != "model_base"]
    if task == "classification":
        best = others.sort_values("F1", ascending=False).iloc[0]["key"]
    else:
        best = others.sort_values("MAE").iloc[0]["key"]
    return {"models": models, "results": results, "best": best, "pos": pos, "binary": binary,
            "X_test": X_test, "y_test": y_test, "split": (len(X_train), len(X_test))}


def summary_text(target, task, out, features, threshold):
    """Short text version of the results, used for the AI explanation."""
    results = out["results"].copy()
    results["Model"] = results["key"].map(pl)
    table = results.drop(columns="key").round(3).to_string(index=False)
    tree = out["models"]["model_tree"]
    imp = pd.Series(tree.feature_importances_, index=out["X_test"].columns).nlargest(3).round(2)
    goal = f"{target} >= {threshold} (yes/no)" if threshold is not None else target
    return (f"Predictive model on the uploaded data.\nTarget: {goal}\nTask: {task}\n"
            f"Features: {', '.join(map(str, features))}\nTrain/test rows: {out['split']}\n"
            f"Results on the test set:\n{table}\nBest model: {pl(out['best'])}\n"
            f"Top features (decision tree importance):\n{imp.to_string()}")


def tree_dot(tree, columns, class_names, highlight=None):
    """Graphviz picture of the decision tree in the app's dark blue style."""
    dot = export_graphviz(tree, out_file=None, feature_names=list(map(str, columns)),
                          class_names=class_names, filled=False, rounded=True,
                          impurity=False, proportion=True, precision=2)
    lines = []
    for line in dot.splitlines():
        if line.startswith("node ["):
            line = ('node [shape=box, style="filled, rounded", color="#3B82F6", fillcolor="#111827", '
                    'fontcolor="#E2E8F0", fontname="helvetica"] ;')
        elif line.startswith("edge ["):
            line = ('edge [fontname="helvetica", color="#64748B", fontcolor="#93C5FD"] ;\n'
                    'bgcolor="transparent";')
        elif highlight is not None and f"class = {highlight}" in line and line.endswith("] ;"):
            line = line[:-3] + ', fillcolor="#1D4ED8"] ;'
        lines.append(line)
    dot = "\n".join(lines)
    return dot.replace('headlabel="True"', f'headlabel="{pl("yes")}"') \
              .replace('headlabel="False"', f'headlabel="{pl("no")}"')


def ordered_values(series):
    """Distinct values in a natural order (weekdays in week order)."""
    values = series.dropna().unique().tolist()
    if set(map(str, values)) <= set(WEEKDAYS):
        return [d for d in WEEKDAYS if d in set(map(str, values))]
    return sorted(values, key=lambda v: (isinstance(v, str), v))


def axis_values(series, as_category):
    """Values to put on one axis of the probability map."""
    if pd.api.types.is_numeric_dtype(series) and series.name not in as_category \
            and series.nunique() > MAX_MAP_VALUES:
        return np.linspace(series.min(), series.max(), 15).round(2).tolist()
    return ordered_values(series)[:MAX_MAP_VALUES]


def stepper(done):
    """Progress bar of the five steps; finished steps are blue, the current one pulses."""
    items = "".join(
        f'<div class="pm-step{" done" if i < done else " now" if i == done else ""}">'
        f'<b>{i + 1}</b><span>{html.escape(name)}</span></div>'
        for i, name in enumerate(pl("steps")))
    st.markdown(f'<div class="pm-steps">{items}</div>', unsafe_allow_html=True)


def step_title(n, key):
    st.markdown(f'<div class="pm-h"><span>{pl("step")} {n}</span>{html.escape(pl(key))}</div>',
                unsafe_allow_html=True)


def tiles(cards):
    """Metric cards in the app's KPI style, each with an animated bar."""
    body = "".join(
        f'<div class="kpi-card"><div class="kpi-value">{html.escape(v)}</div>'
        f'<div class="kpi-title">{html.escape(t)}</div><div class="kpi-sub">{html.escape(s)}</div>'
        + (f'<div class="pm-bar"><i style="width:{min(max(bar, 0), 1) * 100:.0f}%"></i></div>'
           if bar is not None else "") + "</div>"
        for v, t, s, bar in cards)
    st.markdown(f'<div class="kpi-grid" style="grid-template-columns: repeat({len(cards)}, minmax(0, 1fr));">'
                f'{body}</div>', unsafe_allow_html=True)


def chart(fig, key, height=320):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), dragmode=False,
                      legend=dict(orientation="h", yanchor="top", y=-0.15))
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, key=key)


def gauge(value, title):
    """Probability dial in the app's blue palette."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number={"suffix": "%", "font": {"size": 40, "color": "#60A5FA"}},
        title={"text": title, "font": {"size": 15}},
        gauge={"axis": {"range": [0, 100], "tickcolor": "#64748B"},
               "bar": {"color": "#3B82F6", "thickness": 0.32},
               "bgcolor": "rgba(30,41,59,.6)", "borderwidth": 0,
               "steps": [{"range": [0, 40], "color": "rgba(30,58,138,.25)"},
                         {"range": [40, 70], "color": "rgba(37,99,235,.25)"},
                         {"range": [70, 100], "color": "rgba(96,165,250,.25)"}]}))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=0))
    return fig


@st.fragment
def render_predictor(df, file_key, explain_fn=None):
    """Draw the whole predictive-model tab. Clicks inside it rerun only this tab."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.subheader(pl("header"))
    st.caption(pl("intro").format(rows=f"{len(df):,}"))
    progress = st.empty()
    done = 0

    # Step 1: the question
    with st.container(border=True, key="pm_card_1"):
        step_title(1, "s1")
        targets = [c for c in df.columns
                   if not is_id_like(c) and not pd.api.types.is_datetime64_any_dtype(df[c])]
        cols = st.columns([2, 2, 1])
        target = cols[0].selectbox(pl("target"), targets, index=None, placeholder=pl("pick"),
                                   key=f"pm_target_{file_key}")
        threshold, task = None, "classification"
        if target is not None:
            y_raw = df[target].dropna()
            if pd.api.types.is_numeric_dtype(y_raw) and y_raw.nunique() > MAX_CLASSES:
                mode = cols[1].radio(pl("mode"), ["thr", "reg"], horizontal=True,
                                     format_func=lambda m: pl("mode_" + m), key=f"pm_mode_{file_key}")
                if mode == "thr":
                    threshold = cols[2].number_input(pl("threshold"), value=float(y_raw.median()),
                                                     key=f"pm_thr_{file_key}_{target}")
                else:
                    task = "regression"
            elif y_raw.nunique() > MAX_CLASSES:
                st.warning(pl("too_many_classes").format(n=y_raw.nunique()))
                target = None
            elif y_raw.nunique() < 2:
                st.warning(pl("one_class"))
                target = None

        if target is not None:
            if threshold is not None:
                question = pl("q_thr").format(col=html.escape(str(target)), thr=f"{threshold:g}")
                share = (y_raw >= threshold).mean()
                dist = f"{pl('yes')}: {share:.1%} · {pl('no')}: {1 - share:.1%}"
            elif task == "classification":
                question = pl("q_cls").format(col=html.escape(str(target)))
                dist = " · ".join(f"{html.escape(str(k))}: {v:.1%}"
                                  for k, v in y_raw.value_counts(normalize=True).items())
            else:
                question = pl("q_reg").format(col=html.escape(str(target)))
                dist = ""
            st.markdown(f'<div class="pm-box">{question}<small>{dist}</small></div>',
                        unsafe_allow_html=True)
            done = 1

    if target is None:
        with progress:
            stepper(done)
        return

    # Step 2: the features
    with st.container(border=True, key="pm_card_2"):
        step_title(2, "s2")
        st.caption(pl("s2_help"))
        table, skipped = feature_table(df, target)
        edited = st.data_editor(
            table, hide_index=True, width="stretch", key=f"pm_feat_{file_key}_{target}",
            disabled=[pl("col_name"), pl("col_status"), pl("col_reason")],
            column_config={pl("col_pick"): st.column_config.CheckboxColumn(width="small")})
        if skipped:
            st.caption(pl("skipped").format(cols=", ".join(skipped)))
        chosen = set(edited.loc[edited[pl("col_pick")], pl("col_name")])
        features = [c for c in df.columns if str(c) in chosen]
        numeric_feats = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
        as_category = []
        if numeric_feats:
            as_category = st.multiselect(pl("as_cat"), numeric_feats, key=f"pm_cat_{file_key}_{target}")
        if features:
            done = 2

    # Step 3: training
    signature = (target, threshold, task, tuple(map(str, features)), tuple(map(str, as_category)), df.shape)
    trained_key = f"pm_trained_{file_key}"
    just_trained = False
    with st.container(border=True, key="pm_card_3"):
        step_title(3, "s3")
        clicked = st.button(pl("train"), type="primary", key=f"pm_train_{file_key}", disabled=not features)
        st.caption(pl("train_note"))
        if not features:
            st.info(pl("need_features"))
        elif clicked:
            X, y = build_xy(df, target, features, as_category, threshold)
            if len(y) < 20:
                st.warning(pl("too_few"))
            elif y.nunique() < 2:
                st.warning(pl("one_class"))
            else:
                second = "model_logit" if task == "classification" else "model_linear"
                with st.status(pl("training"), expanded=True) as status:
                    st.write(pl("st_prep"))
                    out = train_models(X, y, task)
                    for line in (pl("st_split").format(train=f"{out['split'][0]:,}", test=f"{out['split'][1]:,}"),
                                 pl("st_base"), pl("st_tree"), pl("st_second").format(model=pl(second)),
                                 pl("st_compare")):
                        time.sleep(0.3)
                        st.write(line)
                    status.update(label=pl("st_done"), state="complete", expanded=False)
                st.session_state[trained_key] = signature
                st.session_state.pop(f"pm_ai_{file_key}", None)
                just_trained = True
        elif st.session_state.get(trained_key) not in (None, signature):
            st.info(pl("changed"))

    if not features or st.session_state.get(trained_key) != signature:
        with progress:
            stepper(done)
        return
    if just_trained:
        st.toast(pl("toast"))

    X, y = build_xy(df, target, features, as_category, threshold)
    out = train_models(X, y, task)
    best_key = out["best"]
    best_model = out["models"][best_key]
    scores = out["results"].set_index("key")
    binary = out["binary"]
    pos_name = pl("yes") if threshold is not None else str(out["pos"])
    pos_index = list(best_model.classes_).index(out["pos"]) if binary else None

    def label(value):
        if threshold is not None:
            return pl("yes") if value == 1 else pl("no")
        return str(value)

    # Step 4: the result in plain language
    with st.container(border=True, key="pm_card_4"):
        step_title(4, "s4")
        st.caption(pl("split").format(train=f"{out['split'][0]:,}", test=f"{out['split'][1]:,}"))
        if task == "classification":
            acc, base = scores.loc[best_key, "Accuracy"], scores.loc["model_base", "Accuracy"]
            st.markdown('<p class="pm-big">' + pl("sent_cls").format(
                model=html.escape(pl(best_key)), acc=f"{acc:.1%}", base=f"{base:.1%}") + "</p>",
                unsafe_allow_html=True)
            prec, rec = scores.loc[best_key, "Precision"], scores.loc[best_key, "Recall"]
            prec_sub = pl("prec_s").format(pos=pos_name, n=round(prec * 10)) if binary else pl("avg_s")
            rec_sub = pl("rec_s").format(pos=pos_name, n=round(rec * 10)) if binary else pl("avg_s")
            tiles([(f"{acc:.1%}", pl("acc_t"), pl("acc_s").format(n=round(acc * 10)), acc),
                   (f"{prec:.1%}", "Precision", prec_sub, prec),
                   (f"{rec:.1%}", "Recall", rec_sub, rec)])
            main, beat = acc, acc - base >= 0.02
        else:
            mae, base = scores.loc[best_key, "MAE"], scores.loc["model_base", "MAE"]
            r2 = scores.loc[best_key, "R2"]
            st.markdown('<p class="pm-big">' + pl("sent_reg").format(
                model=html.escape(pl(best_key)), mae=f"{mae:,.2f}", base=f"{base:,.2f}") + "</p>",
                unsafe_allow_html=True)
            tiles([(f"{mae:,.2f}", pl("mae_t"), pl("mae_s"), None),
                   (f"{r2:.2f}", "R²", pl("r2_s").format(p=f"{max(r2, 0):.0%}"), r2),
                   (f"{base:,.2f}", pl("base_t"), pl("base_s"), None)])
            main, beat = r2, r2 > 0.05
        if not beat:
            st.warning(pl("no_beat"))
        if main >= TOO_GOOD:
            st.error(pl("too_good").format(score=f"{main:.3f}"))

        tree = out["models"]["model_tree"]
        with st.expander(pl("importance"), expanded=True):
            imp = pd.Series(tree.feature_importances_, index=X.columns).nlargest(8).sort_values()
            imp = imp[imp > 0]
            fig = px.bar(x=imp.values, y=imp.index, orientation="h", text_auto=".2f",
                         color=imp.values, color_continuous_scale=["#1E40AF", "#60A5FA"])
            fig.update_layout(xaxis_title=None, yaxis_title=None, coloraxis_showscale=False)
            chart(fig, f"pm_imp_{file_key}", height=60 + 34 * len(imp))

        with st.expander(pl("rules")):
            st.caption(pl("rules_note").format(pos=pos_name) if binary else pl("rules_note_plain"))
            names = [label(c) for c in tree.classes_] if task == "classification" else None
            st.graphviz_chart(tree_dot(tree, X.columns, names, label(out["pos"]) if binary else None))

        with st.expander(pl("compare")):
            results = out["results"].copy()
            results.insert(0, "Model", results.pop("key").map(pl))
            st.dataframe(results.round(3), hide_index=True, width="stretch")
            metrics = ["Accuracy", "Precision", "Recall"] if task == "classification" else ["MAE"]
            long = results.melt(id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Score")
            fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group", text_auto=".2f",
                         color_discrete_sequence=COLORS)
            chart(fig, f"pm_cmp_{file_key}")

        if task == "classification":
            with st.expander(pl("cm")):
                classes = list(best_model.classes_)
                cm = confusion_matrix(out["y_test"], best_model.predict(out["X_test"]), labels=classes)
                names = [label(c) for c in classes]
                fig = px.imshow(cm, x=names, y=names, text_auto=True, color_continuous_scale="Blues",
                                labels=dict(x=pl("predicted"), y=pl("actual"), color=""))
                fig.update_layout(coloraxis_showscale=False)
                chart(fig, f"pm_cm_{file_key}", height=300)

    # Step 5: use the model
    with st.container(border=True, key="pm_card_5"):
        step_title(5, "s5")
        st.caption(pl("live"))
        left, right = st.columns([3, 2], vertical_alignment="center")
        inputs = {}
        with left:
            boxes = st.columns(2)
            for i, col_name in enumerate(features):
                series = df[col_name].dropna()
                box = boxes[i % 2]
                key = f"pm_in_{file_key}_{i}_{col_name}"
                numeric = pd.api.types.is_numeric_dtype(series)
                if numeric and col_name not in as_category and series.nunique() > MAX_SLIDER_VALUES:
                    inputs[col_name] = box.slider(str(col_name), float(series.min()), float(series.max()),
                                                  float(series.median()), key=key)
                elif numeric:
                    values = ordered_values(series)
                    inputs[col_name] = box.select_slider(str(col_name), values,
                                                         value=values[len(values) // 2], key=key)
                else:
                    values = ordered_values(series)
                    mode_value = series.mode().iloc[0]
                    inputs[col_name] = box.selectbox(str(col_name), values,
                                                     index=values.index(mode_value), key=key)
        row = encode(pd.DataFrame([inputs]), as_category, X.columns)
        with right:
            if binary:
                p = best_model.predict_proba(row)[0, pos_index]
                st.plotly_chart(gauge(p * 100, pl("proba_of").format(pos=pos_name)), width="stretch",
                                config={"displaylogo": False, "staticPlot": True}, key=f"pm_gauge_{file_key}")
            elif task == "classification":
                value = best_model.predict(row)[0]
                st.markdown(f'<div class="pm-box">{pl("pred_class").format(value=html.escape(label(value)))}</div>',
                            unsafe_allow_html=True)
            else:
                value = best_model.predict(row)[0]
                tiles([(f"{value:,.2f}", pl("pred_value"), f"{target}", None)])

        # Probability map over two features, everything else fixed at the inputs above
        if task == "regression" or binary:
            st.markdown(f"**{pl('map') if binary else pl('map_reg')}**")
            st.caption(pl("map_note"))
            names = [str(c) for c in features]
            if len(features) >= 2:
                pick = st.columns(2)
                x_name = pick[0].selectbox(pl("map_x"), names, index=0, key=f"pm_mx_{file_key}")
                y_name = pick[1].selectbox(pl("map_y"), [n for n in names if n != x_name], index=0,
                                           key=f"pm_my_{file_key}")
                x_col = features[names.index(x_name)]
                y_col = features[names.index(y_name)]
                x_vals, y_vals = axis_values(df[x_col], as_category), axis_values(df[y_col], as_category)
            else:
                x_col, y_col = features[0], None
                x_vals, y_vals = axis_values(df[x_col], as_category), [None]
            grid = pd.DataFrame([{**inputs, x_col: xv, **({y_col: yv} if y_col is not None else {})}
                                 for yv in y_vals for xv in x_vals])
            encoded = encode(grid[features], as_category, X.columns)
            values = best_model.predict_proba(encoded)[:, pos_index] * 100 if binary else best_model.predict(encoded)
            matrix = np.array(values).reshape(len(y_vals), len(x_vals))
            fig = px.imshow(matrix, x=[str(v) for v in x_vals],
                            y=[str(v) for v in y_vals] if y_col is not None else [""],
                            color_continuous_scale=BLUES,
                            aspect="auto", labels=dict(x=str(x_col), y=str(y_col or ""), color=""),
                            zmin=0 if binary else None, zmax=100 if binary else None)
            fig.update_traces(hovertemplate="%{x} · %{y}<br>%{z:.0f}" + ("%" if binary else "") + "<extra></extra>")
            chart(fig, f"pm_map_{file_key}", height=110 + 34 * len(y_vals))

        if binary:
            ranked = df.loc[X.index].copy()
            ranked["Probability"] = best_model.predict_proba(X)[:, pos_index].round(3)
            ranked = ranked.sort_values("Probability", ascending=False)
            st.download_button(pl("risk_dl"), ranked.to_csv(index=False).encode("utf-8-sig"),
                               file_name="prediction_action_list.csv", mime="text/csv",
                               key=f"pm_risk_dl_{file_key}")
        st.caption(pl("limits"))

        # AI explanation last, so nothing below it flickers while Gemini is writing
        if explain_fn is not None:
            ai_key = f"pm_ai_{file_key}"
            cached = st.session_state.get(ai_key)
            if cached and cached[0] == signature:
                st.markdown(cached[1])
            elif st.button(pl("explain"), key=f"pm_explain_{file_key}"):
                language = "Arabic" if st.session_state.get("lang") == "ar" else "English"
                question = (f"Explain these model results in {language} for a business decision maker: "
                            "which model to trust and why, what the top features mean, the main risks "
                            "(leakage, small data, correlation vs causation) and one actionable "
                            "recommendation. Use only the numbers given. Keep it under 200 words.")
                with st.spinner(pl("explaining")):
                    pieces = explain_fn(question, [], summary_text(target, task, out, features, threshold))
                    first = next(pieces, "")
                text = st.write_stream(_chain(first, pieces))
                st.session_state[ai_key] = (signature, text)

    with progress:
        stepper(5)


def _chain(first, rest):
    yield first
    yield from rest
