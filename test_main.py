from unittest.mock import patch, Mock
from fastapi.testclient import TestClient
from main import app

from google.genai import errors

client = TestClient(app)

def test_analyze_feedback_short_review():
    response = client.post(
        "/analyze-feedback",
        json={"review": "Good"}
    )

    assert response.status_code == 422

def test_analyze_feedback_review():
    fake_response = Mock()

    fake_response.text = """
    {
        "sentiment": "Positive",
        "delivery_feedback": "",
        "product_feedback": "Excellent product quality"
    }
    """
    with patch(
      "main.client.models.generate_content",
            return_value=fake_response
    ):

        response = client.post(
            "/analyze-feedback",
            json={"review": "Excellent product quality"}
        )

    assert response.status_code == 200

    data = response.json()

    assert data["sentiment"] == "Positive"
    assert data["delivery_feedback"] == ""
    assert data["product_feedback"] == "Excellent product quality"


def test_analyze_feedback_negative_review():
    fake_response = Mock()

    fake_response.text = """
    {
        "sentiment":"Negative",
        "delivery_feedback":"Delivery was late",
        "product_feedback":"Product quality is terrible"
    }
    """

    with patch(
        "main.client.models.generate_content",
        return_value=fake_response
    ):

        response = client.post(
            "/analyze-feedback",
            json={"review": "The Product quality is terrible and delivery was late."}
        )

    assert response.status_code == 200

    data = response.json()

    assert data["sentiment"] == "Negative"
    assert data["delivery_feedback"] == "Delivery was late"
    assert data["product_feedback"] == "Product quality is terrible"


def test_analyze_feedback_mixed_review():
    fake_response = Mock()

    fake_response.text = """
    {
        "sentiment":"Mixed",
        "delivery_feedback":"Delivery was very late",
        "product_feedback":"Product quality is excellent"
    }
    """

    with patch(
        "main.client.models.generate_content",
        return_value=fake_response
    ):

        response = client.post(
            "/analyze-feedback",
            json={"review": "The Product quality is excellent and delivery was very late."}
        )

    assert response.status_code == 200

    data = response.json()

    assert data["sentiment"] == "Mixed"
    assert data["delivery_feedback"] == "Delivery was very late"
    assert data["product_feedback"] == "Product quality is excellent"

def test_analyze_feedback_invalid_sentiment():
    fake_response = Mock()

    fake_response.text = """
    {
        "sentiment":"Very happy",
        "delivery_feedback":"Delivery was on time",
        "product_feedback":"Product quality is excellent"
    }
    """

    with patch(
        "main.client.models.generate_content",
        return_value=fake_response
    ):

        response = client.post(
            "/analyze-feedback",
            json={"review": "The product quality is excellent and delivery was on time"}
        )

    assert response.status_code == 502
    data = response.json()
    assert data["detail"] == "AI returned an invalid response format."


def test_analyze_feedback_invalid_json():
    fake_response = Mock()

    fake_response.text = """
    {
    "sentiment": "Positive",
    "delivery_feedback": "",
    "product_feedback": "Excellent product quality"
    """

    with patch(
        "main.client.models.generate_content",
        return_value=fake_response
    ):

        response = client.post(
            "/analyze-feedback",
            json={"review": "The product quality is excellent and delivery is bad"}
        )

    assert response.status_code == 502
    data = response.json()
    assert data["detail"] == "AI returned an invalid JSON response."


def test_analyze_feedback_invalid_api_key():
    fake_error = errors.APIError(
        code=400,
        response_json={
            "error": {
                "message": "API key not valid. Please pass a valid API key."
            }
        }
    )

    with patch(
        "main.client.models.generate_content",
        side_effect=fake_error
    ):
        response = client.post(
            "/analyze-feedback",
            json={"review": "The product is excellent and delivery was on time"}
        )

    assert response.status_code == 401
    data = response.json()
    assert data["detail"] == "Authentication failed."


def test_analyze_feedback_rate_limit():
    fake_error = errors.APIError(
        code=429,
        response_json={
            "error": {
                "message": "You've exceeded a quota or rate limit."
            }
        }
    )

    with patch(
        "main.client.models.generate_content",
        side_effect=fake_error
    ):
        response = client.post(
            "/analyze-feedback",
            json={"review": "The product is excellent and delivery was on time"}
        )

    assert response.status_code == 429
    data = response.json()
    assert data["detail"] == "You've exceeded a quota or rate limit."


def test_analyze_feedback_empty_response():
    fake_response = Mock()

    fake_response.text = ""

    with patch(
        "main.client.models.generate_content",
        return_value=fake_response
    ):

        response = client.post(
            "/analyze-feedback",
            json={"review": "The product is excellent and delivery was on time."}
        )

    assert response.status_code == 502
    data = response.json()
    assert data["detail"] == "AI returned an empty response."


def test_analyze_feedback_server_error():
    fake_error = errors.APIError(
        code=500,
        response_json={
            "error": {
                "message": "An error occurred while communicating with the AI service."
            }
        }
    )

    with patch(
        "main.client.models.generate_content",
        side_effect=fake_error
    ):
        response = client.post(
            "/analyze-feedback",
            json={"review": "The product is excellent and delivery was on time"}
        )

    assert response.status_code == 500
    data = response.json()
    assert data["detail"] == "An error occurred while communicating with the AI service."


def test_ask_question_success():
    fake_response = Mock()
    fake_response.text = "AI is stand for artificial intelligence. Which working based on data."
    fake_usage = Mock(
        total_token_count = 32,
        prompt_token_count= 12,
        candidates_token_count= 17
    )

    fake_response.usage_metadata = fake_usage

    with patch(
        "main.client.models.generate_content",
        return_value=fake_response
    ):
        response = client.post(
            "/ask",
            json={"question": "What is artificial intelligence?", "temperature":0.5}

        )

    assert response.status_code == 200
    data = response.json()
    assert data["total_tokens"] == 32
    assert data["input_tokens"] == 12
    assert data["output_tokens"] == 17

    assert data["received_question"] == "What is artificial intelligence?"
    assert data["temperature"] == 0.5
    assert data["response"] == "AI is stand for artificial intelligence. Which working based on data."


def test_ask_question_short_input():
    response = client.post(
        "/ask",
        json={"question": "wh", "temperature": 0.5}
    )

    assert response.status_code == 422


def test_ask_question_invalid_temperature():
    response = client.post(
        "/ask",
        json={"question": "What is AI?", "temperature": 1.5}
    )

    assert response.status_code == 422


def test_ask_question_empty_response():
    fake_response = Mock()
    fake_response.text = ""

    with patch(
        "main.client.models.generate_content",
        return_value=fake_response
    ):

        response = client.post(
            "/ask",
            json={"question": "What is AI?", "temperature": 0.5}
        )

    assert response.status_code == 502
    data = response.json()
    assert data["detail"] == "AI returned an empty response."


def test_ask_question_invalid_api_key():
    fake_error = errors.APIError(
        code=400,
        response_json= {
            "error": {
                "message": "API key not valid. Please pass a valid API key."
            }
        }
    )

    with patch(
        "main.client.models.generate_content",
        side_effect=fake_error
    ):

        response = client.post(
            "/ask",
            json={"question": "What is AI?", "temperature": 0.5}
        )

    assert response.status_code == 401
    data = response.json()
    assert data["detail"] == "Authentication failed."
