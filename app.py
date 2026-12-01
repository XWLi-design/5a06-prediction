from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
FEATURES = ["rpm", "travel_mm_min", "layer_mm"]

st.set_page_config(
    page_title="5A06搅拌摩擦增材预测",
    layout="centered",
)

st.title("5A06铝合金增材成形与性能预测")
st.write("输入转速、行进速度和单层层高，预测成形质量及拉伸性能。")


@st.cache_resource
def load_models():
    quality = joblib.load(ROOT / "models" / "quality_bundle.joblib")
    regression = joblib.load(ROOT / "models" / "svr_bundle.joblib")
    return quality, regression


try:
    quality_bundle, regression_bundle = load_models()
except Exception as exc:
    st.error(f"模型加载失败，请检查模型文件及运行环境。错误信息：{exc}")
    st.stop()

if (
    quality_bundle["features"] != FEATURES
    or regression_bundle["features"] != FEATURES
):
    st.error("模型输入与网页不匹配，请使用三项工艺参数训练的模型。")
    st.stop()

is_demo = (
    quality_bundle.get("synthetic", False)
    or regression_bundle.get("synthetic", False)
)

if is_demo:
    st.warning(
        "当前使用模拟数据训练的模型，仅用于演示网站流程。"
        "预测结果尚未经过5A06真实试验验证。"
    )

with st.form("prediction_form"):
    rpm = st.number_input(
        "转速（rpm）",
        min_value=200.0,
        max_value=400.0,
        value=300.0,
        step=10.0,
    )

    travel = st.number_input(
        "行进速度（mm/min）",
        min_value=100.0,
        max_value=350.0,
        value=200.0,
        step=10.0,
    )

    layer = st.number_input(
        "单层层高（mm）",
        min_value=0.8,
        max_value=1.6,
        value=1.2,
        step=0.1,
        format="%.2f",
    )

    submitted = st.form_submit_button("开始预测")

if submitted:
    inputs = pd.DataFrame(
        [[rpm, travel, layer]],
        columns=FEATURES,
    )

    # 同时检查两个模型的训练特征范围
    outside = []

    for name, bundle in [
        ("分类模型", quality_bundle),
        ("回归模型", regression_bundle),
    ]:
        for column, (lower, upper) in bundle["bounds"].items():
            value = float(inputs.iloc[0][column])
            if value < lower or value > upper:
                outside.append(f"{name}的{column}")

    if outside:
        st.warning(
            "输入超过部分模型的训练范围，请选择已有试验支持的参数。"
            + " 涉及项目：" + "、".join(outside)
        )
        st.stop()

    quality = int(quality_bundle["model"].predict(inputs)[0])

    if quality == 0:
        st.error("预测成形不良")
        st.write("该参数组合未通过模型的成形质量筛选。")

    else:
        st.success("预测成形良好")

        outputs = {
            target: float(model.predict(inputs)[0])
            for target, model in regression_bundle["models"].items()
        }

        if not np.isfinite(list(outputs.values())).all():
            st.error("性能预测出现异常，请检查模型。")
            st.stop()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "抗拉强度预测值",
            f"{outputs['uts_MPa']:.1f} MPa",
        )
        col2.metric(
            "屈服强度预测值",
            f"{outputs['yield_MPa']:.1f} MPa",
        )
        col3.metric(
            "伸长率预测值",
            f"{outputs['elongation_pct']:.1f} %",
        )

        st.caption(
            "预测适用于相同材料状态、设备条件和质量判据。"
            "范围内的新参数组合仍需试验验证。"
        )
