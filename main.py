from typing import List
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ComicSearchEngine:

    cover_price_df: pd.DataFrame
    z_comics_df: pd.DataFrame

    def __init__(
        self,
        cover_price_df: pd.DataFrame,
        z_comics_df: pd.DataFrame,
        # columns: List[str],
    ) -> None:
        self.cover_price_df = cover_price_df
        self.z_comics_df = z_comics_df

        # TODO: Document the below
        # https://medium.com/@bhagyarana80/i-built-a-pandas-powered-search-engine-over-10m-rows-using-just-csvs-and-zero-databases-1b492c423547
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=50000)
        self.tfidf_matrix = self.vectorizer.fit_transform(
            # "".join(map(lambda x: self.df[x],columns))
            self.df["Age"]  # TODO: Add more information
            + " "
            + self.df["Genre"]
            + " "
            + self.df["Full Title"]
        )

    @property
    def df(self) -> pd.DataFrame:
        return self.z_comics_df

    def search(self, query, top_k=10) -> pd.DataFrame:
        df = self.z_comics_df
        # TODO: Learn how the below works and document it
        # https://medium.com/@bhagyarana80/i-built-a-pandas-powered-search-engine-over-10m-rows-using-just-csvs-and-zero-databases-1b492c423547
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_indices = scores.argsort()[-top_k:][::-1]
        return df.iloc[top_indices].assign(score=scores[top_indices])


from fastapi import Query

from fastapi import FastAPI, APIRouter, Response, Request
from starlette.background import BackgroundTask
from fastapi.routing import APIRoute
from starlette.types import Message
from typing import Dict, Any

import logging


app = FastAPI()
logging.basicConfig(filename="info.log", level=logging.DEBUG)


def log_info(req_body, res_body):
    logging.info(req_body)
    logging.info(res_body)


# not needed when using FastAPI>=0.108.0.
"""
async def set_body(request: Request, body: bytes):
    async def receive() -> Message:
        return {'type': 'http.request', 'body': body}
    request._receive = receive
"""


@app.middleware("http")
async def some_middleware(request: Request, call_next):
    req_body = await request.body()
    # await set_body(request, req_body)  # not needed when using FastAPI>=0.108.0.
    response = await call_next(request)

    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk)
    res_body = b"".join(chunks)

    task = BackgroundTask(log_info, req_body, res_body)
    return Response(
        content=res_body,
        status_code=response.status_code,
        headers=dict(response.headers),
        media_type=response.media_type,
        background=task,
    )


# There does not seem to be a good way to join these, as the data is too inconsistant to join

# This one has less information
cover_price_df = pd.read_csv("./Covrprice_Portfolio.csv.csv", sep=";").fillna("")

# This one has more information
z_comics_df = pd.read_csv("./export_comics (version 1)(in).csv").fillna("")

df = z_comics_df

print(df.describe())

# sns.barplot(df, x="Age", y="Value")
# plt.show()
print(df.columns)

search_engine = ComicSearchEngine(cover_price_df, z_comics_df)

print(search_engine.search("Batman #1"))


@app.get("/search")
def search_api(q: str = Query(...)):
    results = search_engine.search(q)
    return results.to_dict(orient="records")
