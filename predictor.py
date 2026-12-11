"""Predictive model tab for Dashboard Co-pilot Agent.

A guided, five-step flow that works on any uploaded file:
1. the question (target), 2. the features, 3. training,
4. the result in plain language, 5. using the model.
Baseline + Decision Tree + Logistic/Linear Regression, scored on a 25% test set.
"""

import html
import re

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

MAX_CLASSES = 10          # more classes than this is not a simple classification
MAX_TEXT_LEVELS = 50      # text columns with more values than this are skipped
LEAK_CORR = 0.9           # a feature this correlated with a numeric target may be leakage
TOO_GOOD = 0.98           # a test score above this is suspicious
COLORS = ["#2563EB", "#8B5CF6", "#38BDF8"]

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
        "rules": "قواعد شجرة القرار",
        "s5": "استخدم النموذج",
        "predict_btn": "تنبأ",
        "pred_result": "التوقع: <b>{value}</b>",
        "pred_proba": " · الاحتمال {p}",
        "risk_dl": "تحميل قائمة العمل CSV",
        "explain": "اشرح النتيجة بلغة العمل",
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
        "rules": "Decision tree rules",
        "s5": "Use the model",
        "predict_btn": "Predict",
        "pred_result": "Prediction: <b>{value}</b>",
        "pred_proba": " · probability {p}",
        "risk_dl": "Download the action list (CSV)",
        "explain": "Explain the result in business terms",
        "limits": "Model limits: correlation is not causation, results hold for this data only, and the split is random.",
        "model_base": "Baseline",
        "model_tree": "Decision Tree",
        "model_logit": "Logistic Regression",
        "model_linear": "Linear Regression",
    },
}

CSS = """
<style>
.pm-steps { display: flex; gap: 10px; margin: 6px 0 18px; flex-wrap: wrap; }
.pm-step { flex: 1; min-width: 110px; display: flex; align-items: center; gap: 10px;
    padding: 10px 12px; border-radius: 10px; color: #94a3b8;
    background: rgba(15, 23, 42, .6); border: 1px solid rgba(100, 116, 139, .3); }
.pm-step b { width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center;
    background: #1f2937; color: #cbd5e1; font-size: .85rem; flex: none; }
.pm-step.done { color: #e2e8f0; border-color: rgba(59, 130, 246, .5); }
.pm-step.done b { background: #2563eb; color: #fff; }
.pm-h { font-size: 1.15rem; font-weight: 700; margin: 2px 0 10px; }
.pm-h span { color: #60a5fa; margin-inline-end: 8px; }
.pm-box { margin-top: 6px; padding: 12px 14px; border-radius: 10px;
    background: rgba(37, 99, 235, .12); border: 1px solid rgba(59, 130, 246, .35); }
.pm-box small { display: block; color: #94a3b8; margin-top: 4px; }
.pm-box.hot { background: rgba(239, 68, 68, .12); border-color: rgba(239, 68, 68, .35); }
.pm-big { font-size: 1.3rem; line-height: 1.7; margin: 4px 0 14px; }
.pm-big em { font-style: normal; color: #60a5fa; font-weight: 700; }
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


def build_xy(df, target, features, as_category, threshold=None):
    """Turn the chosen columns into a numeric X and a target y."""
    data = df[features + [target]].dropna(subset=[target]).copy()
    y = (data[target] >= threshold).astype(int) if threshold is not None else data[target]
    X = data[features].copy()
    for col in as_category:
        X[col] = X[col].astype(str)
    numeric = X.select_dtypes(include="number").columns
    X[numeric] = X[numeric].fillna(X[numeric].median())
    X = pd.get_dummies(X, dummy_na=False).astype(float)
    return X, y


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
            f"Features: {', '.join(features)}\nTrain/test rows: {out['split']}\n"
            f"Results on the test set:\n{table}\nBest model: {pl(out['best'])}\n"
            f"Top features (decision tree importance):\n{imp.to_string()}")


def stepper(done):
    """Progress bar of the five steps; the first `done` steps are highlighted."""
    items = "".join(
        f'<div class="pm-step{" done" if i < done else ""}"><b>{i + 1}</b><span>{html.escape(name)}</span></div>'
        for i, name in enumerate(pl("steps")))
    st.markdown(f'<div class="pm-steps">{items}</div>', unsafe_allow_html=True)


def step_title(n, key):
    st.markdown(f'<div class="pm-h"><span>{pl("step")} {n}</span>{html.escape(pl(key))}</div>',
                unsafe_allow_html=True)


def tiles(cards):
    """Metric cards using the app's KPI card style."""
    body = "".join(
        f'<div class="kpi-card"><div class="kpi-value">{html.escape(v)}</div>'
        f'<div class="kpi-title">{html.escape(t)}</div><div class="kpi-sub">{html.escape(s)}</div></div>'
        for v, t, s in cards)
    st.markdown(f'<div class="kpi-grid" style="grid-template-columns: repeat({len(cards)}, minmax(0, 1fr));">'
                f'{body}</div>', unsafe_allow_html=True)


def chart(fig, key, height=320):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), dragmode=False,
                      legend=dict(orientation="h", yanchor="top", y=-0.15))
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, key=key)


def render_predictor(df, file_key, explain_fn=None):
    """Draw the whole predictive-model tab."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.subheader(pl("header"))
    st.caption(pl("intro").format(rows=f"{len(df):,}"))
    progress = st.empty()
    done = 0

    # Step 1: the question
    with st.container(border=True):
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
    with st.container(border=True):
        step_title(2, "s2")
        st.caption(pl("s2_help"))
        table, skipped = feature_table(df, target)
        edited = st.data_editor(
            table, hide_index=True, width="stretch", key=f"pm_feat_{file_key}_{target}",
            disabled=[pl("col_name"), pl("col_status"), pl("col_reason")],
            column_config={pl("col_pick"): st.column_config.CheckboxColumn(width="small")})
        if skipped:
            st.caption(pl("skipped").format(cols=", ".join(skipped)))
        features = edited.loc[edited[pl("col_pick")], pl("col_name")].tolist()
        features = [c for c in df.columns if str(c) in features]
        numeric_feats = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
        as_category = []
        if numeric_feats:
            as_category = st.multiselect(pl("as_cat"), numeric_feats, key=f"pm_cat_{file_key}_{target}")
        if features:
            done = 2

    # Step 3: training
    signature = (target, threshold, task, tuple(features), tuple(as_category), df.shape)
    trained_key = f"pm_trained_{file_key}"
    with st.container(border=True):
        step_title(3, "s3")
        if st.button(pl("train"), type="primary", key=f"pm_train_{file_key}", disabled=not features):
            st.session_state[trained_key] = signature
            st.session_state.pop(f"pm_ai_{file_key}", None)
        st.caption(pl("train_note"))
        if not features:
            st.info(pl("need_features"))
        elif st.session_state.get(trained_key) not in (None, signature):
            st.info(pl("changed"))

    if not features or st.session_state.get(trained_key) != signature:
        with progress:
            stepper(done)
        return

    X, y = build_xy(df, target, features, as_category, threshold)
    if len(y) < 20:
        st.warning(pl("too_few"))
        return
    if y.nunique() < 2:
        st.warning(pl("one_class"))
        return
    with st.spinner(""):
        out = train_models(X, y, task)
    best_key = out["best"]
    best_model = out["models"][best_key]
    scores = out["results"].set_index("key")
    pos_name = pl("yes") if threshold is not None else str(out["pos"])

    def label(value):
        if threshold is not None:
            return pl("yes") if value == 1 else pl("no")
        return str(value)

    # Step 4: the result in plain language
    with st.container(border=True):
        step_title(4, "s4")
        st.caption(pl("split").format(train=f"{out['split'][0]:,}", test=f"{out['split'][1]:,}"))
        if task == "classification":
            acc, base = scores.loc[best_key, "Accuracy"], scores.loc["model_base", "Accuracy"]
            st.markdown('<p class="pm-big">' + pl("sent_cls").format(
                model=html.escape(pl(best_key)), acc=f"{acc:.1%}", base=f"{base:.1%}") + "</p>",
                unsafe_allow_html=True)
            prec, rec = scores.loc[best_key, "Precision"], scores.loc[best_key, "Recall"]
            prec_sub = pl("prec_s").format(pos=pos_name, n=round(prec * 10)) if out["binary"] else pl("avg_s")
            rec_sub = pl("rec_s").format(pos=pos_name, n=round(rec * 10)) if out["binary"] else pl("avg_s")
            tiles([
                (f"{acc:.1%}", pl("acc_t"), pl("acc_s").format(n=round(acc * 10))),
                (f"{prec:.1%}", "Precision", prec_sub),
                (f"{rec:.1%}", "Recall", rec_sub),
            ])
            main, beat = acc, acc - base >= 0.02
        else:
            mae, base = scores.loc[best_key, "MAE"], scores.loc["model_base", "MAE"]
            r2 = scores.loc[best_key, "R2"]
            st.markdown('<p class="pm-big">' + pl("sent_reg").format(
                model=html.escape(pl(best_key)), mae=f"{mae:,.2f}", base=f"{base:,.2f}") + "</p>",
                unsafe_allow_html=True)
            tiles([
                (f"{mae:,.2f}", pl("mae_t"), pl("mae_s")),
                (f"{r2:.2f}", "R²", pl("r2_s").format(p=f"{max(r2, 0):.0%}")),
                (f"{base:,.2f}", pl("base_t"), pl("base_s")),
            ])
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
                         color_discrete_sequence=[COLORS[1]])
            fig.update_layout(xaxis_title=None, yaxis_title=None)
            chart(fig, f"pm_imp_{file_key}", height=60 + 34 * len(imp))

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

        with st.expander(pl("rules")):
            st.code(export_text(tree, feature_names=list(X.columns)), language=None)

    # Step 5: use the model
    with st.container(border=True):
        step_title(5, "s5")
        with st.form(f"pm_form_{file_key}", border=False):
            boxes = st.columns(min(len(features), 4))
            inputs = {}
            for i, col_name in enumerate(features):
                series = df[col_name].dropna()
                box = boxes[i % len(boxes)]
                if pd.api.types.is_numeric_dtype(series) and col_name not in as_category:
                    inputs[col_name] = box.number_input(str(col_name), value=float(series.median()))
                else:
                    inputs[col_name] = box.selectbox(str(col_name), sorted(series.unique().tolist(), key=str))
            submitted = st.form_submit_button(pl("predict_btn"), type="primary")
        if submitted:
            row = pd.DataFrame([inputs])
            for col_name in as_category:
                row[col_name] = row[col_name].astype(str)
            row = pd.get_dummies(row).astype(float).reindex(columns=X.columns, fill_value=0)
            value = best_model.predict(row)[0]
            text = pl("pred_result").format(
                value=f"{value:,.2f}" if task == "regression" else html.escape(label(value)))
            hot = ""
            if out["binary"]:
                p = best_model.predict_proba(row)[0, list(best_model.classes_).index(out["pos"])]
                text += pl("pred_proba").format(p=f"{p:.0%}")
                hot = " hot" if value == out["pos"] else ""
            st.markdown(f'<div class="pm-box{hot}">{text}</div>', unsafe_allow_html=True)

        buttons = st.columns(2)
        if out["binary"]:
            ranked = df.loc[X.index].copy()
            ranked["Probability"] = best_model.predict_proba(X)[:, list(best_model.classes_).index(out["pos"])]
            ranked = ranked.sort_values("Probability", ascending=False).round({"Probability": 3})
            buttons[0].download_button(pl("risk_dl"), ranked.to_csv(index=False).encode("utf-8-sig"),
                                       file_name="prediction_action_list.csv", mime="text/csv",
                                       key=f"pm_risk_dl_{file_key}", width="stretch")
        ai_key = f"pm_ai_{file_key}"
        if explain_fn is not None and buttons[1].button(pl("explain"), key=f"pm_explain_{file_key}",
                                                         width="stretch"):
            language = "Arabic" if st.session_state.get("lang") == "ar" else "English"
            question = (f"Explain these model results in {language} for a business decision maker: "
                        "which model to trust and why, what the top features mean, the main risks "
                        "(leakage, small data, correlation vs causation) and one actionable "
                        "recommendation. Use only the numbers given.")
            st.session_state[ai_key] = st.write_stream(
                explain_fn(question, [], summary_text(target, task, out, features, threshold)))
        elif st.session_state.get(ai_key):
            st.markdown(st.session_state[ai_key])
        st.caption(pl("limits"))

    with progress:
        stepper(5)
