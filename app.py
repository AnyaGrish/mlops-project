"""Streamlit-приложение для анализа предсказаний модели.

Запуск: streamlit run app.py
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Анализ предсказаний Airbnb", layout="wide")

st.title("Анализ результатов инференса Airbnb")
st.markdown(
    "Загрузите CSV с предсказаниями. Ожидается колонка `predicted_price` "
    "(или `price`, если колонка называется иначе)."
)


# Загрузка файлов

col1, col2 = st.columns(2)

with col1:
    st.subheader("Новая выборка")
    new_file = st.file_uploader("Загрузите CSV с новыми предсказаниями", type=["csv"], key="new")

with col2:
    st.subheader("Базовая выборка")
    base_file = st.file_uploader("Загрузите CSV с базовыми предсказаниями", type=["csv"], key="base")


def load_csv(file):
    df = pd.read_csv(file)
    return df


def find_pred_col(df):
    for col in ["predicted_price", "prediction", "price"]:
        if col in df.columns:
            return col
    return None



# Анализ новой выборки


if new_file is not None:
    df_new = load_csv(new_file)
    pred_col = find_pred_col(df_new)

    if pred_col is None:
        st.error(
            "В CSV не найдена колонка с предсказаниями. "
            "Ожидается одна из: `predicted_price`, `prediction`, `price`."
        )
    else:
        st.subheader("Сводка по новой выборке")

        c1, c2, c3 = st.columns(3)
        c1.metric("Количество объектов", len(df_new))
        c2.metric("Среднее предсказание", f"{df_new[pred_col].mean():.2f}")
        c3.metric("Медиана предсказания", f"{df_new[pred_col].median():.2f}")

        st.markdown("**Распределение предсказаний (по значениям):**")
        st.write(df_new[pred_col].value_counts().head(20))

        st.markdown("**Описательные статистики:**")
        st.write(df_new.describe())

        # Визуализация 1: гистограмма распределения предсказаний
        st.markdown("**Гистограмма распределения предсказаний:**")
        fig1, ax1 = plt.subplots()
        ax1.hist(df_new[pred_col].dropna(), bins=30, color="steelblue", edgecolor="black")
        ax1.set_xlabel(pred_col)
        ax1.set_ylabel("Частота")
        st.pyplot(fig1)

        # Визуализация 2: scatter двух числовых признаков
        numeric_cols = df_new.select_dtypes(include="number").columns.tolist()
        numeric_cols = [c for c in numeric_cols if c != pred_col]
        if len(numeric_cols) >= 2:
            st.markdown("**Scatter-plot двух числовых признаков:**")
            x_col = st.selectbox("Ось X", numeric_cols, index=0)
            y_col = st.selectbox("Ось Y", numeric_cols, index=1)
            fig2, ax2 = plt.subplots()
            ax2.scatter(df_new[x_col], df_new[pred_col], alpha=0.5, color="darkorange")
            ax2.set_xlabel(x_col)
            ax2.set_ylabel(pred_col)
            st.pyplot(fig2)

    # Сравнение с базовой выборкой
   
    if base_file is not None:
        df_base = load_csv(base_file)
        base_pred_col = find_pred_col(df_base)

        if base_pred_col is None:
            st.warning("В базовой выборке не найдена колонка с предсказаниями.")
        else:
            st.subheader("Сравнение базовой и новой выборок")

            fig_cmp, ax_cmp = plt.subplots()
            ax_cmp.hist(
                df_base[base_pred_col].dropna(),
                bins=30,
                alpha=0.5,
                label="Базовая",
                color="gray",
                edgecolor="black",
            )
            ax_cmp.hist(
                df_new[pred_col].dropna(),
                bins=30,
                alpha=0.5,
                label="Новая",
                color="steelblue",
                edgecolor="black",
            )
            ax_cmp.set_xlabel("Предсказание")
            ax_cmp.set_ylabel("Частота")
            ax_cmp.legend()
            st.pyplot(fig_cmp)

            st.markdown("**Средние предсказания:**")
            st.write(pd.DataFrame({
                "Выборка": ["Базовая", "Новая"],
                "Среднее": [df_base[base_pred_col].mean(), df_new[pred_col].mean()],
                "Медиана": [df_base[base_pred_col].median(), df_new[pred_col].median()],
            }))
else:
    st.info("Загрузите CSV с предсказаниями, чтобы увидеть анализ.")
