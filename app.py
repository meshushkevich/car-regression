from pathlib import Path
import pickle

import pandas as pd
import streamlit as st

from car_features import RAW_COLUMNS, model_features

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    with (ROOT / "cars_model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_training_data():
    return pd.read_csv(ROOT / "data/cars/train.csv").drop_duplicates(subset=RAW_COLUMNS)


st.title("Оценка стоимости автомобиля")
artifact = load_model()
pipeline = artifact["pipeline"]
prediction_tab, eda_tab, weights_tab = st.tabs(["Прогноз", "Данные", "Коэффициенты"])

with prediction_tab:
    st.write("Загрузите CSV с признаками автомобилей. Цена в файле не нужна.")
    template = load_training_data()[RAW_COLUMNS].head(3)
    st.download_button("CSV с примером", template.to_csv(index=False), "example.csv", "text/csv")
    upload = st.file_uploader("CSV с автомобилями", type="csv")
    if upload is not None:
        try:
            data = pd.read_csv(upload)
            missing = sorted(set(RAW_COLUMNS) - set(data.columns))
            if missing:
                st.error("Не хватает столбцов: " + ", ".join(missing))
            elif data.empty:
                st.error("В файле нет строк для прогноза.")
            else:
                inputs = model_features(data, engineered=artifact["engineered"])
                prices = pipeline.predict(inputs)
                result = data.assign(predicted_price=prices.round(2))
                st.dataframe(result)
                st.download_button("Скачать прогнозы", result.to_csv(index=False),
                                   "predictions.csv", "text/csv")
        except (ValueError, TypeError) as error:
            st.error(f"Не удалось обработать CSV. {error}")

with eda_tab:
    train = load_training_data()
    st.subheader("Распределение цен")
    counts = train["selling_price"].value_counts(bins=20, sort=False)
    st.bar_chart(pd.Series(counts.to_numpy(), index=counts.index.mid), x_label="Цена", y_label="Число машин")
    st.subheader("Медианная цена по году выпуска")
    st.line_chart(train.groupby("year")["selling_price"].median(), x_label="Год", y_label="Цена")
    st.subheader("Медианная цена по типу коробки передач")
    st.bar_chart(train.groupby("transmission")["selling_price"].median(), y_label="Цена")

with weights_tab:
    st.write("Показаны 20 коэффициентов с наибольшим модулем. Числовые признаки стандартизованы.")
    coefficients = pd.Series(
        pipeline[-1].coef_, index=pipeline["features"].get_feature_names_out()
    )
    top = coefficients.sort_values(key=abs, ascending=False).head(20)
    chart = top.rename_axis("Признак").reset_index(name="Коэффициент")
    st.bar_chart(chart, x="Признак", y="Коэффициент", horizontal=True, sort=False)
