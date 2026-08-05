from fraud_detection.repositories import JsonFraudRepository
from fraud_detection.tools import build_tools


def test_repository_typed_lookups(repository: JsonFraudRepository) -> None:
    profile = repository.get_user_profile("user_normal")
    assert profile is not None
    assert profile.average_amount == 80
    assert len(repository.get_recent_transactions("user_normal", limit=1)) == 1
    assert repository.get_device("device_known") is not None
    assert repository.get_merchant("merchant_safe") is not None
    assert repository.get_user_profile("unknown") is None
    assert repository.get_recent_transactions("unknown") == []


def test_all_four_tools_and_missing_data(repository: JsonFraudRepository) -> None:
    tools = {item.name: item for item in build_tools(repository)}
    assert set(tools) == {
        "get_user_profile",
        "get_recent_transactions",
        "check_device",
        "check_merchant",
    }
    assert tools["get_user_profile"].invoke({"user_id": "user_normal"})["found"] is True
    assert tools["get_user_profile"].invoke({"user_id": "missing"})["found"] is False
    device = tools["check_device"].invoke({"device_id": "device_known", "user_id": "user_normal"})
    assert device["data"]["known_for_user"] is True
