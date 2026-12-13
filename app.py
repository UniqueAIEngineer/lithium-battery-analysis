import streamlit as st
import pandas as pd
import joblib

model, FEATS, LOW, HIGH = joblib.load("random_forest_model.joblib")

st.title("リチウムイオン電池 劣化判定ツール")
st.caption("内部抵抗（Re・Rct）から劣化を判定します。容量は使いません")
st.caption("学習データの範囲：Re 0.036〜0.107 Ω、Rct 0.060〜0.139 Ω（範囲外の値は判定の信頼性が下がります）")

re_first = st.number_input("最初のRe（Ω）",min_value=0.001,value=0.050,format="%.4f")
re_now = st.number_input("今のRe（Ω）",min_value=0.001,value=0.055,format="%.4f")
rct = st.number_input("今のRct（Ω）",min_value=0.001,value=0.083,format="%.4f")

if st.button("判定"):
    re_ratio = re_now/re_first
    x = pd.DataFrame([[re_ratio, rct]], columns=FEATS)
    prob = model.predict_proba(x)[0,1]

    st.write("Reの倍率:", round(re_ratio, 3))
    st.write("劣化の確率:", round(prob, 2))
    st.progress(float(prob))

    if prob >= HIGH:
        st.error("警報：劣化の可能性が高い（交換を検討してください）")
    elif prob >= LOW:
        st.warning("注意：要確認（容量を測って確かめてください）")
    else:
        st.success("正常です")

with st.expander("判定基準の説明"):
    st.markdown(f"""
- 劣化の確率が {HIGH} 以上なら「警報」、{LOW} 以上 {HIGH} 未満なら「注意」、{LOW} 未満なら「正常」
- {LOW} の閾値：劣化の見逃しを少なくするために低めに置いた
- {HIGH} の閾値：これを超えると、警報で拾える劣化が大きく減るため
""")