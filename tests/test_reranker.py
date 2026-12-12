import unittest
import os
from unittest.mock import AsyncMock, patch

from langchain_core.documents import Document

import main
from modules.reranker import RerankingError, parse_ranked_indices


class ParseRankedIndicesTests(unittest.TestCase):
    def test_parses_json_fenced_ranking(self):
        response = '```json\n{"ranked_indices": [2, 0, 1]}\n```'

        self.assertEqual(parse_ranked_indices(response, 3), [2, 0, 1])

    def test_rejects_duplicate_or_missing_indices(self):
        response = '{"ranked_indices": [1, 1, 2]}'

        with self.assertRaises(RerankingError):
            parse_ranked_indices(response, 3)

    def test_rejects_indices_outside_candidate_list(self):
        response = '{"ranked_indices": [0, 1, 3]}'

        with self.assertRaises(RerankingError):
            parse_ranked_indices(response, 3)


class RecommendRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_passes_reranked_context_to_generation_prompt(self):
        movie = Document(
            page_content="A linguist makes first contact with an alien species.",
            metadata={"title": "Arrival", "year": "2016"},
        )
        generated_json = (
            '[{"title":"Arrival","year":"2016","genre":"Sci-Fi",'
            '"reason":"Thoughtful science fiction."}]'
        )

        with patch.dict(os.environ, {"ENABLE_RERANKING": "true"}):
            with self.assertLogs("movie-recs", level="INFO") as captured:
                with (
                    patch(
                        "main.retrieve_movie_documents",
                        new_callable=AsyncMock,
                        return_value=[movie],
                    ),
                    patch(
                        "main.rerank_documents",
                        new_callable=AsyncMock,
                        return_value=[movie],
                    ) as rerank,
                    patch(
                        "main.call_openrouter",
                        new_callable=AsyncMock,
                        return_value=generated_json,
                    ) as generate,
                ):
                    response = await main.recommend(
                        main.RecommendRequest(favorite_movies=["Interstellar"], count=1)
                    )

        self.assertEqual(response.recommendations[0].title, "Arrival")
        self.assertEqual(rerank.await_args.args[1], [movie])
        self.assertIn(movie.page_content, generate.await_args.args[1])
        log_output = "\n".join(captured.output)
        for stage in (
            "Recommendation request received",
            "Fetching candidate movie documents",
            "Fetched 1 candidate movie documents",
            "Sending 1 candidate documents for reranking",
            "Reranking complete; got 1 ranked documents",
            "Building the final prompt with ranked document context",
            "Calling the recommendation model",
            "Recommendation model returned output; parsing response",
            "Sending recommendation response to client (count=1)",
        ):
            self.assertIn(stage, log_output)
        self.assertNotIn("Interstellar", log_output)
        self.assertNotIn(movie.page_content, log_output)

    async def test_skips_reranking_when_switch_is_false(self):
        movie = Document(
            page_content="A linguist makes first contact with an alien species.",
            metadata={"title": "Arrival", "year": "2016"},
        )
        generated_json = (
            '[{"title":"Arrival","year":"2016","genre":"Sci-Fi",'
            '"reason":"Thoughtful science fiction."}]'
        )

        with patch.dict(os.environ, {"ENABLE_RERANKING": "false"}):
            with (
                patch(
                    "main.retrieve_movie_documents",
                    new_callable=AsyncMock,
                    return_value=[movie],
                ),
                patch("main.rerank_documents", new_callable=AsyncMock) as rerank,
                patch(
                    "main.call_openrouter",
                    new_callable=AsyncMock,
                    return_value=generated_json,
                ) as generate,
            ):
                response = await main.recommend(
                    main.RecommendRequest(favorite_movies=["Interstellar"], count=1)
                )

        self.assertEqual(response.recommendations[0].title, "Arrival")
        rerank.assert_not_awaited()
        self.assertIn(movie.page_content, generate.await_args.args[1])


if __name__ == "__main__":
    unittest.main()
