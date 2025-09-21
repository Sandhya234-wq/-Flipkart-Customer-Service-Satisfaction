# FlipSatisfy_streamlit_app.py
# Streamlit app (user-friendly) for FlipSatisfy: rule-based + ML pipeline
# Requirements: streamlit, joblib, pandas, textblob, sklearn (already in model). 

import streamlit as st
import pandas as pd
import joblib
from textblob import TextBlob
import io
import os

st.set_page_config(page_title="FlipSatisfy: Customer Satisfaction", layout="wide")

# ------------------------- Helpers -------------------------
POSITIVE_WORDS = ['good','great','happy','excellent','satisfied','nice','awesome','correct','thanks','thank']
NEGATIVE_WORDS = ['poor','bad','worst','unsatisfied','delay','wrong','complaint','issue','problem','not']


def safe_load_model(path='G:\GitDemo\Flipkart_Project\FlipSatisfy_best_model_final.joblib'):
    """Try to load saved model. If not found, return None and show warning in app."""
    try:
        mdl = joblib.load(path)
        return mdl
    except Exception:
        return None


def compute_sentiment(remarks: str) -> float:
    """Return sentiment polarity normalized to [0,1]. 0 = very negative, 1 = very positive."""
    if not isinstance(remarks, str) or remarks.strip() == "":
        return 0.5
    pol = TextBlob(str(remarks)).sentiment.polarity  # -1..1
    return float((pol + 1) / 2)


def rule_based_decision(item_price: float, remarks: str) -> (int, float, str):
    """Apply business rules first. Returns (label, prob, reason). label:1=satisfied,0=dissatisfied"""
    r = (remarks or "").lower()

    # Rule: positive words => satisfied
    for w in POSITIVE_WORDS:
        if f"{w}" in r:
            return 1, 0.95, f"Positive word detected: '{w}'"

    # Rule: negative words => dissatisfied
    for w in NEGATIVE_WORDS:
        if f"{w}" in r:
            return 0, 0.05, f"Negative word detected: '{w}'"

    # Rule: high priced items have higher chance of dissatisfaction
    if item_price is not None and item_price > 15000:
        # compute sentiment and reduce
        sent = compute_sentiment(remarks)
        prob = max(0.0, sent * 0.6)  # price penalty
        label = 1 if prob >= 0.5 else 0
        return label, prob, "High price penalty applied"

    return None, None, "No rule triggered"


def ml_predict(model, input_df: pd.DataFrame) -> (int, float):
    """Run the saved pipeline model. Expects same columns used during training.
    Returns (label, probability_of_satisfied).
    """
    # compute sentiment columns if not present
    if 'sentiment_polarity' not in input_df.columns:
        input_df['sentiment_polarity'] = input_df['Customer Remarks'].fillna("").apply(lambda x: compute_sentiment(x))
    if 'sentiment_subjectivity' not in input_df.columns:
        input_df['sentiment_subjectivity'] = input_df['Customer Remarks'].fillna("").apply(lambda x: TextBlob(str(x)).sentiment.subjectivity)

    pred = model.predict(input_df)
    try:
        proba = model.predict_proba(input_df)[:,1]
    except Exception:
        # if no predict_proba
        proba = [None]*len(pred)
    return pred, proba


def stars_from_prob(prob: float) -> str:
    if prob is None:
        return "---"
    if prob >= 0.9:
        return "★★★★★"
    if prob >= 0.75:
        return "★★★★"
    if prob >= 0.6:
        return "★★★"
    if prob >= 0.4:
        return "★★"
    return "★"


# ------------------------- App Layout -------------------------

st.title("🌟 FlipSatisfy — Customer Satisfaction Prediction")
st.write("Combined business-rule + ML pipeline. Rules have priority, ML used as fallback.")

# Load model once
MODEL_PATH = st.sidebar.text_input('Model file path', value='FlipSatisfy_best_model_balanced.joblib')
model = safe_load_model(MODEL_PATH)
if model is None:
    st.sidebar.warning(f"Model not found at '{MODEL_PATH}'. App will use rule-based decisions only.")
else:
    st.sidebar.success("Model loaded successfully.")

# Tabs for single prediction / batch / about
tab1, tab2, tab3 = st.tabs(["Single Prediction","Batch CSV","About & Export"])

with tab1:
    st.header("Single customer interaction")
    col1, col2 = st.columns([1,1])
    with col1:
        item_price = st.number_input("Item Price (₹)", min_value=0.0, value=18999.0, step=1.0)
        connected_handling_time = st.number_input("Connected Handling Time (seconds)", min_value=0.0, value=427.0, step=1.0)
        channel_name = st.selectbox("Channel", options=["Inbound","Outcall"], index=0)
        category = st.selectbox("Category", options=["Cancellation","Returns","Order Related","Product Queries"], index=0)
    with col2:
        sub_category = st.text_input("Sub-category", value="Not Needed")
        agent_shift = st.selectbox("Agent Shift", options=["Morning","Evening","Night"], index=0)
        tenure_bucket = st.selectbox("Tenure Bucket", options=["0-30","On Job Training",">90"], index=0)
        customer_remarks = st.text_area("Customer Remarks", value="")

    # Live quick sentiment preview
    sent_preview = compute_sentiment(customer_remarks)
    st.caption(f"Sentiment polarity (preview) = {sent_preview:.2f}  — 0 negative, 1 positive")

    if st.button("Predict"):
        # First try rules
        rule_label, rule_prob, reason = rule_based_decision(item_price, customer_remarks)
        if rule_label is not None:
            label = rule_label
            prob = rule_prob
            source = "Rule"
        else:
            # fallback to ML if available
            if model is not None:
                input_df = pd.DataFrame({
                    'Item_price':[item_price],
                    'connected_handling_time':[connected_handling_time],
                    'channel_name':[channel_name],
                    'category':[category],
                    'Sub-category':[sub_category],
                    'Agent Shift':[agent_shift],
                    'Tenure Bucket':[tenure_bucket],
                    'Customer Remarks':[customer_remarks]
                })
                preds, prob_arr = ml_predict(model, input_df)
                label = int(preds[0])
                prob = float(prob_arr[0]) if prob_arr[0] is not None else None
                source = "ML"
            else:
                # no ML model -> default neutral
                sent = compute_sentiment(customer_remarks)
                label = 1 if sent >= 0.5 else 0
                prob = sent
                source = "Rule(fallback)"

        # Display result
        stars = stars_from_prob(prob)
        st.markdown("---")
        if label == 1:
            st.success(f"✅ Predicted Satisfaction: **Satisfied** (source: {source})")
        else:
            st.error(f"❌ Predicted Satisfaction: **Dissatisfied** (source: {source})")

        if prob is not None:
            st.info(f"Probability of being satisfied: **{prob*100:.1f}%**")
        else:
            st.info("Probability: not available from model")

        st.markdown(f"**Customer Rating:** {stars}")
        st.caption(f"Reason: {reason}")

with tab2:
    st.header("Batch predictions – upload CSV")
    st.write("Upload a CSV with the required columns. We'll return predictions + probability + stars.")
    uploaded = st.file_uploader("Upload CSV file", type=['csv'])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Error reading CSV: {e}")
            df = None
        if df is not None:
            required = ['Item_price','connected_handling_time','channel_name','category','Sub-category','Agent Shift','Tenure Bucket','Customer Remarks']
            missing = [c for c in required if c not in df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                # apply rules first row-wise
                labels = []
                probs = []
                sources = []
                stars_list = []
                for _, row in df.iterrows():
                    rl, rp, reason = rule_based_decision(row['Item_price'], row.get('Customer Remarks', ''))
                    if rl is not None:
                        lab = rl; pr = rp; src = 'Rule'
                    else:
                        if model is not None:
                            inp = pd.DataFrame([{
                                'Item_price': row['Item_price'],
                                'connected_handling_time': row['connected_handling_time'],
                                'channel_name': row['channel_name'],
                                'category': row['category'],
                                'Sub-category': row['Sub-category'],
                                'Agent Shift': row['Agent Shift'],
                                'Tenure Bucket': row['Tenure Bucket'],
                                'Customer Remarks': row['Customer Remarks']
                            }])
                            preds, prob_arr = ml_predict(model, inp)
                            lab = int(preds[0])
                            pr = float(prob_arr[0]) if prob_arr[0] is not None else None
                            src = 'ML'
                        else:
                            sent = compute_sentiment(row.get('Customer Remarks',''))
                            lab = 1 if sent >= 0.5 else 0
                            pr = sent
                            src = 'Rule(fallback)'
                    labels.append(lab)
                    probs.append(pr)
                    sources.append(src)
                    stars_list.append(stars_from_prob(pr))

                out = df.copy()
                out['predicted_satisfaction'] = labels
                out['satisfied_probability'] = probs
                out['prediction_source'] = sources
                out['star_rating'] = stars_list

                st.success("Predictions generated")
                st.dataframe(out.head(100))

                # Download button
                csv = out.to_csv(index=False).encode('utf-8')
                st.download_button(label='Download predictions CSV', data=csv, file_name='FlipSatisfy_predictions.csv', mime='text/csv')

with tab3:
    st.header("About & Next steps")
    st.write("This app uses simple business rules (priority) + ML model (fallback). You can:")
    st.markdown("- Tune the rule list (positive/negative words).\n- Retrain ML model with more labeled data.\n- Save the pipeline including preprocessor and model so ml_predict works smoothly.")
    st.write("Files in working dir:")
    try:
        files = os.listdir('.')
        st.write(files)
    except Exception:
        pass

# Footer
st.markdown('---')
st.caption('Built for FlipSatisfy — combine simple business logic with ML to get reliable, user-friendly predictions.')
