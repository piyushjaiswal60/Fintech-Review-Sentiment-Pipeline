"""Offline tests; these do not load or download Hugging Face models."""

import unittest

from src.nlp_engine.sentiment_model import (
    ASPECT_DESCRIPTIONS,
    GENERAL_ASPECT,
    NLPProcessor,
    _normalize_for_rules,
    is_high_severity,
    score_aspect_rules,
    sentiment_rule_override,
)


def rule_aspect(text):
    ranked = score_aspect_rules(text)
    return ranked[0][0] if ranked else GENERAL_ASPECT


class AspectRoutingTests(unittest.TestCase):
    def test_generic_reviews_stay_overall(self):
        for text in ["good", "nice app", "super", "marvelous", "really good app satisfied"]:
            with self.subTest(text=text):
                self.assertEqual(rule_aspect(text), GENERAL_ASPECT)

    def test_server_problem_is_technical(self):
        self.assertEqual(rule_aspect("to much server problem"), "App Reliability & Technical Issues")

    def test_server_outage_linked_to_failed_payments_is_technical(self):
        self.assertEqual(
            rule_aspect("always server down and many times payment failed"),
            "App Reliability & Technical Issues",
        )

    def test_security_mention_is_security(self):
        self.assertEqual(
            rule_aspect("best all time and easy to use also best security"),
            "Account Access & Security",
        )

    def test_blocked_account_is_account_access(self):
        self.assertEqual(
            rule_aspect("why unnecessary block i was try so many to open but some problem issue"),
            "Account Access & Security",
        )

    def test_hinglish_transaction_history(self):
        text = "transection history show nhi hoti h balance amount bhi correct show nhi karta bahot irritate hota hai"
        self.assertEqual(rule_aspect(text), "UPI Payments & Transactions")

    def test_rewards_complaint(self):
        self.assertEqual(
            rule_aspect("no reward iam not satisfaction this not like good and safe transaction"),
            "Rewards, Cashback & Offers",
        )

    def test_credit_score(self):
        self.assertEqual(rule_aspect("credit score is not showing every time"), "Credit, Loans & Financial Products")

    def test_customer_support_complaint(self):
        text = "I had raised a simple complaint and they still have not resolved it after six months"
        self.assertEqual(rule_aspect(text), "Customer Support & Complaint Resolution")

    def test_money_not_received_is_payments(self):
        text = "i am still not able to receive money in my gpay account and no help received from gpay team"
        self.assertEqual(rule_aspect(text), "UPI Payments & Transactions")

    def test_reward_improvement_is_rewards(self):
        self.assertEqual(
            rule_aspect("reward need to improve, due to use always customer support"),
            "Rewards, Cashback & Offers",
        )

    def test_feature_request_is_general(self):
        self.assertEqual(rule_aspect("please add a savings option"), GENERAL_ASPECT)

    def test_misspellings_normalized(self):
        normalized = _normalize_for_rules("transection pement recieved plz")
        self.assertIn("transaction", normalized)
        self.assertIn("payment", normalized)
        self.assertIn("received", normalized)
        self.assertIn("please", normalized)


class SentimentRuleTests(unittest.TestCase):
    def test_marvelous_is_positive(self):
        self.assertEqual(sentiment_rule_override("marvelous"), "POSITIVE")

    def test_super_is_positive(self):
        self.assertEqual(sentiment_rule_override("super"), "POSITIVE")

    def test_positive_emoji_only_is_positive(self):
        self.assertEqual(sentiment_rule_override("😄❤️👍"), "POSITIVE")

    def test_refund_request_is_negative(self):
        self.assertEqual(sentiment_rule_override("help me refund payment pleased"), "NEGATIVE")

    def test_server_problem_is_negative(self):
        self.assertEqual(sentiment_rule_override("to much server problem"), "NEGATIVE")

    def test_hinglish_loan_rejection_is_negative(self):
        self.assertEqual(
            sentiment_rule_override("loan no apply veri good nahin Hai mujhe Vishwas nahin Hai"),
            "NEGATIVE",
        )

    def test_feature_improvement_complaint_is_negative(self):
        self.assertEqual(
            sentiment_rule_override("reward need to improve"),
            "NEGATIVE",
        )

    def test_contrast_complaint_wins(self):
        self.assertEqual(sentiment_rule_override("good app but cashback is not received"), "NEGATIVE")

    def test_feature_request_is_neutral(self):
        self.assertEqual(sentiment_rule_override("I want a personal loan"), "NEUTRAL")

    def test_no_issue_neutral(self):
        self.assertEqual(sentiment_rule_override("ok"), "NEUTRAL")
        self.assertEqual(sentiment_rule_override("no issue"), "NEUTRAL")

    def test_without_glitches_not_negative(self):
        self.assertEqual(sentiment_rule_override("without any glitch all transactions are smooth"), "POSITIVE")

    def test_not_bad_is_positive(self):
        self.assertEqual(sentiment_rule_override("not bad"), "POSITIVE")

    def test_high_severity_funds_loss(self):
        self.assertTrue(is_high_severity("money debited but not received", "NEGATIVE"))

    def test_server_issue_not_high_severity(self):
        self.assertFalse(is_high_severity("server is down and app is slow", "NEGATIVE"))


class ModelRoutingGuardTests(unittest.TestCase):
    def test_generic_praise_does_not_call_zero_shot_model(self):
        processor = NLPProcessor.__new__(NLPProcessor)

        def unexpected_model_call(*args, **kwargs):
            raise AssertionError("Zero-shot must not run for generic praise")

        processor.aspect_classifier = unexpected_model_call
        processor.description_to_aspect = {
            description: aspect for aspect, description in ASPECT_DESCRIPTIONS.items()
        }
        aspect, confidence = processor._predict_aspect("really good app satisfied")
        self.assertEqual(aspect, GENERAL_ASPECT)
        self.assertLess(confidence, 0.5)

    def test_zero_shot_only_receives_evidence_backed_candidates(self):
        processor = NLPProcessor.__new__(NLPProcessor)
        processor.description_to_aspect = {
            description: aspect for aspect, description in ASPECT_DESCRIPTIONS.items()
        }
        captured = {}

        def fake_classifier(text, candidate_labels, **kwargs):
            captured["labels"] = list(candidate_labels)
            # "secure payment app" has evidence for Account Security and Payments.
            return {"labels": [candidate_labels[0], candidate_labels[1]], "scores": [0.78, 0.22]}

        processor.aspect_classifier = fake_classifier
        aspect, confidence = processor._predict_aspect("secure payment app")
        self.assertIn(aspect, {"Account Access & Security", "UPI Payments & Transactions"})
        self.assertEqual(len(captured["labels"]), 2)
        self.assertLessEqual(confidence, 0.80)

    def test_rule_sentiment_does_not_need_distilbert_for_clear_word(self):
        processor = NLPProcessor.__new__(NLPProcessor)

        def unexpected_model_call(*args, **kwargs):
            raise AssertionError("DistilBERT should not be needed for clear lexical praise")

        processor.sentiment_analyzer = unexpected_model_call
        self.assertEqual(processor._predict_sentiment("marvelous"), ("POSITIVE", 0.72))


if __name__ == "__main__":
    unittest.main(verbosity=2)
