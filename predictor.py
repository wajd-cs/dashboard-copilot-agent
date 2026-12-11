"""Predictive model tab for Dashboard Co-pilot Agent.

The user uploads any file, picks the column to predict, and the app:
splits the data 75/25, builds a baseline, trains two simple models,
compares them on the test set only, explains the most important features,
warns about data leakage, and lets the user try a prediction.
"""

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
LEAK_CORR_NUMBER = 0.9    # flag features this correlated with a numeric target
LEAK_CORR_CLASS = 0.75    # same check for a yes/no target
TOO_GOOD = 0.98           # a test score above this is suspicious

LABELS = {
    "ar": {
        "tab_dashboard": "📊 لوحة التحليل",
        "tab_predict": "🔮 النموذج التنبؤي",
        "header": "النموذج التنبؤي",
        "intro": "اختر العمود اللي تبي تتنبأ فيه، والمنصة تبني خط أساس ونموذجين وتقارنهم على بيانات ما شافوها.",
        "rows_note": "يعمل على البيانات بعد الفلاتر: {rows} صف.",
        "target": "🎯 وش تبي تتنبأ فيه؟ (الهدف)",
        "mode": "نوع السؤال",
        "mode_reg": "رقم (انحدار)",
        "mode_thr": "نعم أو لا: هل القيمة تتجاوز حد معين؟ (تصنيف)",
        "threshold": "الحد",
        "thr_note": "الهدف = 1 إذا {col} ≥ {thr}، وإلا 0",
        "features": "📥 الخصائص (X)",
        "features_help": "اختر أعمدة تكون معروفة قبل وقوع النتيجة.",
        "as_cat": "أعمدة رقمية أعاملها كفئات (مثل الساعة أو الشهر)",
        "leak_note": "⚠️ تنبيه تسرب: لا تختار أعمدة تنقاس في نفس وقت النتيجة أو بعدها.",
        "skipped": "استبعدت تلقائياً: {cols}",
        "need_features": "اختر خاصية واحدة على الأقل.",
        "too_many_classes": "عمود الهدف فيه {n} فئة، وهذا كثير لنموذج بسيط. اختر عمود آخر أو حوّله لنعم/لا.",
        "one_class": "عمود الهدف فيه قيمة وحدة بس، فما فيه شيء نتنبأ فيه.",
        "too_few": "البيانات قليلة جداً للتقسيم (أقل من 20 صف).",
        "task_cls": "نوع المهمة: **تصنيف**",
        "task_reg": "نوع المهمة: **انحدار**",
        "split": "التدريب: {train} صف (75%) · الاختبار: {test} صف (25%)",
        "balance": "توزيع الهدف",
        "results": "📋 مقارنة النماذج على بيانات الاختبار",
        "best": "🏆 أفضل نموذج: **{model}**",
        "beats": "يتجاوز خط الأساس ({base}) بـ {diff} نقطة.",
        "no_beat": "⚠️ ما تجاوز أي نموذج خط الأساس بوضوح، فالخصائص المختارة ما تفسر الهدف.",
        "too_good": "⚠️ النتيجة أجمل من اللازم ({score}). غالباً فيه تسرب بيانات، راجع الخصائص.",
        "corr_warn": "⚠️ هذي الأعمدة مرتبطة بالهدف بقوة ({cols})، تأكد إنها معروفة قبل النتيجة.",
        "importance": "🔍 أهم الخصائص (من شجرة القرار)",
        "cm": "🧩 أين يخطئ النموذج؟ (Confusion Matrix)",
        "actual": "الواقع",
        "predicted": "التوقع",
        "rules": "🌳 قواعد شجرة القرار",
        "try": "🧪 جرّب تنبؤ",
        "predict_btn": "تنبأ",
        "pred_result": "التوقع: **{value}**",
        "pred_proba": "احتمال الفئة {label}: **{p:.0%}**",
        "risk": "📌 قائمة عمل: أعلى الصفوف احتمالاً",
        "risk_dl": "تحميل القائمة CSV",
        "explain": "✨ اشرح النتيجة بلغة العمل",
        "limits": "حدود النموذج: الارتباط ليس سببية، والنتيجة على هذي البيانات فقط، والتقسيم عشوائي.",
        "model_base": "خط الأساس",
        "model_tree": "شجرة القرار",
        "model_logit": "الانحدار اللوجستي",
        "model_linear": "الانحدار الخطي",
    },
    "en": {
        "tab_dashboard": "📊 Dashboard",
        "tab_predict": "🔮 Predictive Model",
        "header": "Predictive Model",
        "intro": "Pick the column you want to predict. The app builds a baseline and two models and compares them on data they never saw.",
        "rows_note": "Runs on the filtered data: {rows} rows.",
        "target": "🎯 What do you want to predict? (target)",
        "mode": "Question type",
        "mode_reg": "A number (regression)",
        "mode_thr": "Yes / No: is the value above a threshold? (classification)",
        "threshold": "Threshold",
        "thr_note": "Target = 1 if {col} ≥ {thr}, else 0",
        "features": "📥 Features (X)",
        "features_help": "Choose columns that are known before the outcome happens.",
        "as_cat": "Numeric columns to treat as categories (e.g. hour or month)",
        "leak_note": "⚠️ Leakage check: don't pick columns measured at the same time as the outcome or after it.",
        "skipped": "Skipped automatically: {cols}",
        "need_features": "Pick at least one feature.",
        "too_many_classes": "The target has {n} classes, which is too many for a simple model. Pick another column or turn it into yes/no.",
        "one_class": "The target has a single value, so there is nothing to predict.",
        "too_few": "Too few rows to split (fewer than 20).",
        "task_cls": "Task type: **classification**",
        "task_reg": "Task type: **regression**",
        "split": "Training: {train} rows (75%) · Test: {test} rows (25%)",
        "balance": "Target distribution",
        "results": "📋 Model comparison on the test set",
        "best": "🏆 Best model: **{model}**",
        "beats": "Beats the baseline ({base}) by {diff} points.",
        "no_beat": "⚠️ No model clearly beats the baseline, so the chosen features don't explain the target.",
        "too_good": "⚠️ The score looks too good ({score}). This usually means data leakage, review the features.",
        "corr_warn": "⚠️ These columns are strongly correlated with the target ({cols}); make sure they are known before the outcome.",
        "importance": "🔍 Most important features (decision tree)",
        "cm": "🧩 Where does the model go wrong? (confusion matrix)",
        "actual": "Actual",
        "predicted": "Predicted",
        "rules": "🌳 Decision tree rules",
        "try": "🧪 Try a prediction",
        "predict_btn": "Predict",
        "pred_result": "Prediction: **{value}**",
        "pred_proba": "Probability of {label}: **{p:.0%}**",
        "risk": "📌 Action list: rows with the highest probability",
        "risk_dl": "Download the list as CSV",
        "explain": "✨ Explain the result in business terms",
        "limits": "Model limits: correlation is not causation, results hold for this data only, and the split is random.",
        "model_base": "Baseline",
        "model_tree": "Decision Tree",
        "model_logit": "Logistic Regression",
        "model_linear": "Linear Regression",
    },
}

COLORS = ["#2563EB", "#8B5CF6", "#38BDF8", "#94A3B8"]


def pl(key):
    """Label in the current app language."""
    return LABELS[st.session_state.get("lang", "en")][key]


def is_id_like(col):
    return "id" in re.split(r"[\W_]+", str(col).lower())


def candidate_features(df, target):
    """Columns that can be used as features, plus the ones skipped and why."""
    usable, skipped = [], []
    for col in df.columns:
        if col == target:
            continue
        series = df[col]
        if is_id_like(col) or pd.api.types.is_datetime64_any_dtype(series):
            skipped.append(col)
        elif not pd.api.types.is_numeric_dtype(series) and series.nunique() > MAX_TEXT_LEVELS:
            skipped.append(col)
        elif series.nunique() <= 1:
            skipped.append(col)
        else:
            usable.append(col)
    return usable, skipped


def build_xy(df, target, features, as_category, threshold=None):
    """Turn the chosen columns into a numeric X and a target y."""
    data = df[features + [target]].dropna(subset=[target]).copy()
    if threshold is not None:
        y = (data[target] >= threshold).astype(int)
    else:
        y = data[target]
    X = data[features].copy()
    for col in as_category:
        X[col] = X[col].astype(str)
    numeric = X.select_dtypes(include="number").columns
    X[numeric] = X[numeric].fillna(X[numeric].median())
    X = pd.get_dummies(X, dummy_na=False).astype(float)
    return X, y


def positive_label(y):
    """The class we care about: 1 for 0/1 targets, otherwise the rarest class."""
    values = set(y.unique())
    if values <= {0, 1}:
        return 1
    return y.value_counts().idxmin()


@st.cache_data(show_spinner=False)
def train_models(X, y, task):
    """Split 75/25, train baseline + two models, score them on the test set only."""
    stratify = None
    if task == "classification" and y.value_counts().min() >= 2:
        stratify = y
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
            row = {
                "key": key,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0, **avg),
                "Recall": recall_score(y_test, pred, zero_division=0, **avg),
                "F1": f1_score(y_test, pred, zero_division=0, **avg),
            }
            if binary:
                col = list(model.classes_).index(pos)
                row["AUC"] = roc_auc_score(y_test == pos, model.predict_proba(X_test)[:, col])
        else:
            row = {
                "key": key,
                "MAE": mean_absolute_error(y_test, pred),
                "R2": r2_score(y_test, pred),
            }
        rows.append(row)

    results = pd.DataFrame(rows)
    if task == "classification":
        best = results[results["key"] != "model_base"].sort_values("F1", ascending=False).iloc[0]["key"]
    else:
        best = results[results["key"] != "model_base"].sort_values("MAE").iloc[0]["key"]

    return {
        "models": models,
        "results": results,
        "best": best,
        "pos": pos,
        "binary": binary,
        "X_test": X_test,
        "y_test": y_test,
        "split": (len(X_train), len(X_test)),
    }


def strong_correlations(X, target):
    """Feature columns whose correlation with the target is suspiciously high."""
    if not pd.api.types.is_numeric_dtype(target):
        return []
    target = target.loc[X.index].astype(float)
    limit = LEAK_CORR_NUMBER if target.nunique() > MAX_CLASSES else LEAK_CORR_CLASS
    corr = X.corrwith(target).abs().dropna()
    return corr[corr >= limit].sort_values(ascending=False).index.tolist()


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


def render_predictor(df, file_key, explain_fn=None):
    """Draw the whole predictive-model tab."""
    st.subheader(pl("header"))
    st.caption(pl("intro"))
    st.caption(pl("rows_note").format(rows=f"{len(df):,}"))

    targets = [c for c in df.columns
               if not is_id_like(c) and not pd.api.types.is_datetime64_any_dtype(df[c])]
    if not targets:
        return
    target = st.selectbox(pl("target"), targets, key=f"pm_target_{file_key}")
    y_raw = df[target].dropna()

    threshold = None
    if pd.api.types.is_numeric_dtype(y_raw) and y_raw.nunique() > MAX_CLASSES:
        mode = st.radio(pl("mode"), ["thr", "reg"], horizontal=True,
                        format_func=lambda m: pl("mode_" + m), key=f"pm_mode_{file_key}")
        if mode == "thr":
            threshold = st.number_input(pl("threshold"), value=float(y_raw.median()),
                                        key=f"pm_thr_{file_key}_{target}")
            st.caption(pl("thr_note").format(col=target, thr=f"{threshold:g}"))
        task = "classification" if mode == "thr" else "regression"
    else:
        task = "classification"
        if y_raw.nunique() > MAX_CLASSES:
            st.warning(pl("too_many_classes").format(n=y_raw.nunique()))
            return

    usable, skipped = candidate_features(df, target)
    features = st.multiselect(pl("features"), usable, default=usable, help=pl("features_help"),
                              key=f"pm_feat_{file_key}_{target}")
    st.caption(pl("leak_note"))
    if skipped:
        st.caption(pl("skipped").format(cols=", ".join(map(str, skipped))))
    numeric_feats = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    as_category = st.multiselect(pl("as_cat"), numeric_feats, key=f"pm_cat_{file_key}_{target}")

    if not features:
        st.info(pl("need_features"))
        return

    X, y = build_xy(df, target, features, as_category, threshold)
    if len(y) < 20:
        st.warning(pl("too_few"))
        return
    if y.nunique() < 2:
        st.warning(pl("one_class"))
        return

    st.markdown(pl("task_cls") if task == "classification" else pl("task_reg"))
    if task == "classification":
        st.caption(f"{pl('balance')}: " + " · ".join(
            f"{k}: {v:.1%}" for k, v in y.value_counts(normalize=True).items()))

    out = train_models(X, y, task)
    st.caption(pl("split").format(train=f"{out['split'][0]:,}", test=f"{out['split'][1]:,}"))

    # Model comparison table and chart
    st.markdown(f"#### {pl('results')}")
    results = out["results"].copy()
    results.insert(0, "Model", results.pop("key").map(pl))
    st.dataframe(results.round(3), hide_index=True, width="stretch")

    metric_cols = ["Accuracy", "Precision", "Recall"] if task == "classification" else ["MAE"]
    long = results.melt(id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group", text_auto=".2f",
                 color_discrete_sequence=COLORS)
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), dragmode=False,
                      legend=dict(orientation="h", yanchor="top", y=-0.15))
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, key=f"pm_cmp_{file_key}")

    # Best model and honest warnings
    main_metric = "Accuracy" if task == "classification" else "R2"
    scores = out["results"].set_index("key")[main_metric]
    best_score = scores[out["best"]]
    st.success(pl("best").format(model=pl(out["best"])))
    if task == "classification":
        diff = (best_score - scores["model_base"]) * 100
        if diff >= 2:
            st.caption(pl("beats").format(base=f"{scores['model_base']:.1%}", diff=f"{diff:.1f}"))
        else:
            st.warning(pl("no_beat"))
    elif best_score <= 0.05:
        st.warning(pl("no_beat"))
    if best_score >= TOO_GOOD:
        st.error(pl("too_good").format(score=f"{best_score:.3f}"))
    leaks = strong_correlations(X, df[target])
    if leaks:
        st.warning(pl("corr_warn").format(cols=", ".join(leaks[:5])))

    left, right = st.columns(2)

    # Feature importance
    tree = out["models"]["model_tree"]
    imp = pd.Series(tree.feature_importances_, index=X.columns).nlargest(8).sort_values()
    imp = imp[imp > 0]
    with left:
        st.markdown(f"#### {pl('importance')}")
        fig = px.bar(x=imp.values, y=imp.index, orientation="h", text_auto=".2f",
                     color_discrete_sequence=[COLORS[1]])
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), dragmode=False,
                          xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, key=f"pm_imp_{file_key}")

    # Confusion matrix of the best model
    best_model = out["models"][out["best"]]
    with right:
        if task == "classification":
            st.markdown(f"#### {pl('cm')}")
            labels = list(best_model.classes_)
            cm = confusion_matrix(out["y_test"], best_model.predict(out["X_test"]), labels=labels)
            fig = px.imshow(cm, x=[str(v) for v in labels], y=[str(v) for v in labels],
                            text_auto=True, color_continuous_scale="Blues",
                            labels=dict(x=pl("predicted"), y=pl("actual"), color=""))
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                              coloraxis_showscale=False, dragmode=False)
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, key=f"pm_cm_{file_key}")

    with st.expander(pl("rules")):
        st.code(export_text(tree, feature_names=list(X.columns)), language=None)

    # Action list: rows most likely to be the positive class
    if out["binary"]:
        st.markdown(f"#### {pl('risk')}")
        col = list(best_model.classes_).index(out["pos"])
        ranked = df.loc[X.index].copy()
        ranked["Probability"] = best_model.predict_proba(X)[:, col].round(3)
        ranked = ranked.sort_values("Probability", ascending=False)
        st.dataframe(ranked.head(10), hide_index=True, width="stretch")
        st.download_button(pl("risk_dl"), ranked.to_csv(index=False).encode("utf-8-sig"),
                           file_name="prediction_action_list.csv", mime="text/csv",
                           key=f"pm_risk_dl_{file_key}")

    # Try a prediction with the best model
    st.markdown(f"#### {pl('try')}")
    with st.form(f"pm_form_{file_key}"):
        cols = st.columns(min(len(features), 3))
        inputs = {}
        for i, col_name in enumerate(features):
            series = df[col_name].dropna()
            box = cols[i % len(cols)]
            if pd.api.types.is_numeric_dtype(series) and col_name not in as_category:
                inputs[col_name] = box.number_input(str(col_name), value=float(series.median()))
            else:
                options = sorted(series.unique().tolist(), key=str)
                inputs[col_name] = box.selectbox(str(col_name), options)
        submitted = st.form_submit_button(pl("predict_btn"))
    if submitted:
        row = pd.DataFrame([inputs])
        for col_name in as_category:
            row[col_name] = row[col_name].astype(str)
        row = pd.get_dummies(row).astype(float).reindex(columns=X.columns, fill_value=0)
        value = best_model.predict(row)[0]
        shown = f"{value:,.2f}" if task == "regression" else str(value)
        st.info(pl("pred_result").format(value=shown))
        if out["binary"]:
            col = list(best_model.classes_).index(out["pos"])
            st.caption(pl("pred_proba").format(label=out["pos"], p=best_model.predict_proba(row)[0, col]))

    st.caption(pl("limits"))

    # AI explanation in business language
    if explain_fn is not None and st.button(pl("explain"), key=f"pm_explain_{file_key}"):
        language = "Arabic" if st.session_state.get("lang") == "ar" else "English"
        question = (f"Explain these model results in {language} for a business decision maker: "
                    "which model to trust and why, what the top features mean, the main risks "
                    "(leakage, small data, correlation vs causation) and one actionable recommendation. "
                    "Use only the numbers given.")
        st.write_stream(explain_fn(question, [], summary_text(target, task, out, features, threshold)))
