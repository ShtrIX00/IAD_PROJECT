"""Обработка слабоструктурированного источника: тексты обращений.

Слабоструктурированные данные извлекаются из источника тремя способами:
  * векторизация текста — здесь;
  * признаки журнала событий — каналы подачи, ночная доля, разнообразие
    описаний (src/features/build.py);
  * геоданные — разброс координат обращений (src/features/build.py).

Критично для отсутствия утечки: векторизуется ТОЛЬКО поле descriptor,
которое заполняется в момент приёма обращения. Поле resolution_description
появляется после обработки и в векторизацию не попадает — это проверяется
автоматически в src/features/leakage.py.
"""

from __future__ import annotations

import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from src.utils.logging_setup import get_logger

log = get_logger(__name__)

TEXT_PREFIX = "txt_"


class DescriptorVectorizer:
    """TF-IDF + усечённое SVD над описаниями обращений.

    Обучается один раз на обучающем периоде и затем применяется без
    переобучения — иначе словарь будет подглядывать в будущее, что само
    по себе форма утечки.
    """

    def __init__(
        self,
        max_features: int = 300,
        n_components: int = 12,
        min_df: int = 5,
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=max_features,
                min_df=min_df,
                ngram_range=(1, 2),
                sublinear_tf=True,
                strip_accents="unicode",
                lowercase=True,
            )),
            ("svd", TruncatedSVD(n_components=n_components, random_state=random_state)),
        ])
        self.fitted = False
        self.component_names: list[str] = []

    def fit(self, documents: pd.Series) -> DescriptorVectorizer:
        docs = documents.fillna("").astype(str)
        non_empty = docs[docs.str.strip() != ""]
        if len(non_empty) < 10:
            log.warning("Слишком мало текстов для векторизации (%d), компонент не будет", len(non_empty))
            self.fitted = False
            return self

        # n_components не может превышать размер словаря
        vectorizer: TfidfVectorizer = self.pipeline.named_steps["tfidf"]
        matrix = vectorizer.fit_transform(non_empty)
        max_components = max(1, min(self.n_components, matrix.shape[1] - 1))
        svd: TruncatedSVD = self.pipeline.named_steps["svd"]
        svd.n_components = max_components
        svd.fit(matrix)

        self.n_components = max_components
        self.component_names = [f"{TEXT_PREFIX}svd_{i}" for i in range(max_components)]
        self.fitted = True
        explained = float(svd.explained_variance_ratio_.sum())
        log.info(
            "Векторизация текста обучена: словарь %d термов, %d компонент, объяснено %.1f%% дисперсии",
            matrix.shape[1], max_components, 100 * explained,
        )
        return self

    def transform(self, documents: pd.Series) -> pd.DataFrame:
        if not self.fitted:
            return pd.DataFrame(index=documents.index)
        docs = documents.fillna("").astype(str)
        matrix = self.pipeline.named_steps["tfidf"].transform(docs)
        reduced = self.pipeline.named_steps["svd"].transform(matrix)
        return pd.DataFrame(reduced, columns=self.component_names, index=documents.index)

    def fit_transform(self, documents: pd.Series) -> pd.DataFrame:
        return self.fit(documents).transform(documents)

    def top_terms(self, n_terms: int = 8) -> dict[str, list[str]]:
        """Наиболее значимые термы каждой компоненты.

        Нужны, чтобы компоненты SVD можно было интерпретировать, а не
        считать безымянными числами.
        """
        if not self.fitted:
            return {}
        vocab = self.pipeline.named_steps["tfidf"].get_feature_names_out()
        components = self.pipeline.named_steps["svd"].components_
        result: dict[str, list[str]] = {}
        for i, row in enumerate(components):
            top_idx = row.argsort()[::-1][:n_terms]
            result[self.component_names[i]] = [str(vocab[j]) for j in top_idx]
        return result


def aggregate_descriptors(requests: pd.DataFrame) -> pd.DataFrame:
    """Склейка описаний всех обращений за сутки по паре «группа × район».

    Прогноз строится на суточной панели, поэтому тексты отдельных обращений
    надо свернуть до того же уровня. Склейка в один документ — самый простой
    способ, который сохраняет словарный состав дня.
    """
    grouped = (
        requests.groupby(["event_date", "complaint_group", "borough"])["descriptor"]
        .apply(lambda s: " ".join(s.fillna("").astype(str)))
        .reset_index()
        .rename(columns={"event_date": "date", "descriptor": "document"})
    )
    return grouped
