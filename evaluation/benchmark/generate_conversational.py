"""Generator for the V2 Conversational Follow-Up Benchmark (25 dialogs, 100 follow-up turns)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CONVERSATIONAL_PATH = Path(__file__).resolve().parent / "conversational_v1.json"


def build_conversational_benchmark() -> dict[str, Any]:
    """Build 25 multi-turn dialogues (100 follow-up turns) testing V2 F-011 rewriting."""
    dialogs: list[dict[str, Any]] = [
        # 1-5: Borough entity swaps
        {
            "dialog_id": "conv_01",
            "category": "borough_swap",
            "initial_question": "What is the total pickup demand in Manhattan?",
            "follow_ups": [
                {"question": "What about Brooklyn?", "must_contain": ["Brooklyn", "pickup demand"]},
                {"question": "And Queens?", "must_contain": ["Queens", "pickup demand"]},
                {"question": "How about Bronx?", "must_contain": ["Bronx", "pickup demand"]},
                {
                    "question": "And Staten Island?",
                    "must_contain": ["Staten Island", "pickup demand"],
                },
            ],
        },
        {
            "dialog_id": "conv_02",
            "category": "borough_swap",
            "initial_question": "What is the average tip for trips starting in Manhattan?",
            "follow_ups": [
                {"question": "What about Queens?", "must_contain": ["Queens", "average tip"]},
                {"question": "And Brooklyn?", "must_contain": ["Brooklyn", "average tip"]},
                {"question": "Only for yellow taxis.", "must_contain": ["Brooklyn", "yellow"]},
                {"question": "Now green taxis.", "must_contain": ["Brooklyn", "green"]},
            ],
        },
        {
            "dialog_id": "conv_03",
            "category": "borough_swap",
            "initial_question": "What is the total revenue of yellow taxi pickups in Brooklyn?",
            "follow_ups": [
                {
                    "question": "What about Manhattan?",
                    "must_contain": ["Manhattan", "yellow", "total revenue"],
                },
                {
                    "question": "And for green taxis?",
                    "must_contain": ["Manhattan", "green", "total revenue"],
                },
                {
                    "question": "During evening peak.",
                    "must_contain": ["Manhattan", "green", "evening peak"],
                },
                {
                    "question": "What about morning peak?",
                    "must_contain": ["Manhattan", "green", "morning peak"],
                },
            ],
        },
        {
            "dialog_id": "conv_04",
            "category": "borough_swap",
            "initial_question": "How many trips started in Bronx during morning peak?",
            "follow_ups": [
                {"question": "What about evening peak?", "must_contain": ["Bronx", "evening peak"]},
                {"question": "And nighttime?", "must_contain": ["Bronx", "nighttime"]},
                {"question": "What about Queens?", "must_contain": ["Queens", "nighttime"]},
                {"question": "Only on weekends.", "must_contain": ["Queens", "weekends"]},
            ],
        },
        {
            "dialog_id": "conv_05",
            "category": "borough_swap",
            "initial_question": "What is the average trip distance in Manhattan on weekdays?",
            "follow_ups": [
                {
                    "question": "What about weekends?",
                    "must_contain": ["Manhattan", "weekends", "average trip distance"],
                },
                {
                    "question": "And Brooklyn?",
                    "must_contain": ["Brooklyn", "weekends", "average trip distance"],
                },
                {"question": "Only for green taxis.", "must_contain": ["Brooklyn", "green"]},
                {"question": "Now for yellow taxis.", "must_contain": ["Brooklyn", "yellow"]},
            ],
        },
        # 6-10: Zone & airport entity swaps
        {
            "dialog_id": "conv_06",
            "category": "zone_swap",
            "initial_question": "How many trips picked up passengers at JFK Airport?",
            "follow_ups": [
                {
                    "question": "What about LaGuardia Airport?",
                    "must_contain": ["LaGuardia Airport"],
                },
                {"question": "And Newark Airport?", "must_contain": ["Newark Airport"]},
                {
                    "question": "Only for yellow taxis.",
                    "must_contain": ["Newark Airport", "yellow"],
                },
                {
                    "question": "During evening peak.",
                    "must_contain": ["Newark Airport", "evening peak"],
                },
            ],
        },
        {
            "dialog_id": "conv_07",
            "category": "zone_swap",
            "initial_question": (
                "What is the average base fare for trips starting in Midtown Center?"
            ),
            "follow_ups": [
                {
                    "question": "What about Midtown East?",
                    "must_contain": ["Midtown East", "average base fare"],
                },
                {
                    "question": "And Upper East Side South?",
                    "must_contain": ["Upper East Side South", "average base fare"],
                },
                {
                    "question": "How about Upper East Side North?",
                    "must_contain": ["Upper East Side North", "average base fare"],
                },
                {
                    "question": "Sort by total revenue instead.",
                    "must_contain": ["Upper East Side North", "total revenue"],
                },
            ],
        },
        {
            "dialog_id": "conv_08",
            "category": "zone_swap",
            "initial_question": (
                "What is the total revenue generated by trips starting in JFK Airport?"
            ),
            "follow_ups": [
                {
                    "question": "What about LaGuardia Airport?",
                    "must_contain": ["LaGuardia Airport", "total revenue"],
                },
                {
                    "question": "Only on rainy days.",
                    "must_contain": ["LaGuardia Airport", "rainy days"],
                },
                {
                    "question": "What about dry days?",
                    "must_contain": ["LaGuardia Airport", "dry days"],
                },
                {
                    "question": "And on US federal holidays?",
                    "must_contain": ["LaGuardia Airport", "US federal holidays"],
                },
            ],
        },
        {
            "dialog_id": "conv_09",
            "category": "zone_swap",
            "initial_question": "How many morning peak trips started in Midtown Center?",
            "follow_ups": [
                {
                    "question": "What about evening peak?",
                    "must_contain": ["Midtown Center", "evening peak"],
                },
                {
                    "question": "And Times Sq/Theatre District?",
                    "must_contain": ["Times Sq/Theatre District", "evening peak"],
                },
                {
                    "question": "How about Penn Station/Madison Sq West?",
                    "must_contain": ["Penn Station/Madison Sq West", "evening peak"],
                },
                {
                    "question": "Only on weekdays.",
                    "must_contain": ["Penn Station/Madison Sq West", "weekdays"],
                },
            ],
        },
        {
            "dialog_id": "conv_10",
            "category": "zone_swap",
            "initial_question": (
                "What is the average credit card tip for trips starting in Midtown East?"
            ),
            "follow_ups": [
                {
                    "question": "What about JFK Airport?",
                    "must_contain": ["JFK Airport", "average credit card tip"],
                },
                {
                    "question": "And LaGuardia Airport?",
                    "must_contain": ["LaGuardia Airport", "average credit card tip"],
                },
                {
                    "question": "What about average tip rate instead?",
                    "must_contain": ["LaGuardia Airport", "average tip rate"],
                },
                {
                    "question": "Only for yellow taxis.",
                    "must_contain": ["LaGuardia Airport", "yellow"],
                },
            ],
        },
        # 11-15: Metric swaps & ranking adjustments
        {
            "dialog_id": "conv_11",
            "category": "metric_swap",
            "initial_question": "Rank all pickup boroughs by average trip distance.",
            "follow_ups": [
                {
                    "question": "Sort by average base fare instead.",
                    "must_contain": ["average base fare"],
                },
                {
                    "question": "Now by average trip duration.",
                    "must_contain": ["average trip duration"],
                },
                {"question": "And by total revenue.", "must_contain": ["total revenue"]},
                {"question": "Limit to top 3.", "must_contain": ["top 3", "total revenue"]},
            ],
        },
        {
            "dialog_id": "conv_12",
            "category": "metric_swap",
            "initial_question": (
                "Which top 5 taxi zones have the highest pickup demand during evening peak?"
            ),
            "follow_ups": [
                {"question": "What about top 10?", "must_contain": ["top 10", "evening peak"]},
                {"question": "During morning peak.", "must_contain": ["top 10", "morning peak"]},
                {
                    "question": "Sort by total revenue instead.",
                    "must_contain": ["top 10", "total revenue"],
                },
                {"question": "Only on weekdays.", "must_contain": ["top 10", "weekdays"]},
            ],
        },
        {
            "dialog_id": "conv_13",
            "category": "metric_swap",
            "initial_question": "Show top 5 zones by total revenue.",
            "follow_ups": [
                {"question": "What about top 15?", "must_contain": ["top 15", "total revenue"]},
                {
                    "question": "Rank by average base fare instead.",
                    "must_contain": ["top 15", "average base fare"],
                },
                {"question": "Only for green taxis.", "must_contain": ["top 15", "green"]},
                {"question": "In Brooklyn.", "must_contain": ["Brooklyn", "green"]},
            ],
        },
        {
            "dialog_id": "conv_14",
            "category": "metric_swap",
            "initial_question": "What is the average trip duration for yellow taxis on weekdays?",
            "follow_ups": [
                {
                    "question": "What about average trip distance instead?",
                    "must_contain": ["yellow", "weekdays", "average trip distance"],
                },
                {
                    "question": "Now for green taxis.",
                    "must_contain": ["green", "weekdays", "average trip distance"],
                },
                {
                    "question": "What about weekends?",
                    "must_contain": ["green", "weekends", "average trip distance"],
                },
                {"question": "In Queens.", "must_contain": ["Queens", "green", "weekends"]},
            ],
        },
        {
            "dialog_id": "conv_15",
            "category": "metric_swap",
            "initial_question": "What is the total revenue generated by yellow taxis?",
            "follow_ups": [
                {"question": "What about green taxis?", "must_contain": ["green", "total revenue"]},
                {
                    "question": "Sort by average base fare instead.",
                    "must_contain": ["green", "average base fare"],
                },
                {"question": "Break that down by borough.", "must_contain": ["green", "borough"]},
                {"question": "During morning peak.", "must_contain": ["green", "morning peak"]},
            ],
        },
        # 16-20: Weather & holiday drill-downs
        {
            "dialog_id": "conv_16",
            "category": "weather_holiday",
            "initial_question": "How many pickups occurred in Manhattan on rainy days?",
            "follow_ups": [
                {"question": "What about dry days?", "must_contain": ["Manhattan", "dry days"]},
                {"question": "And snowy days?", "must_contain": ["Manhattan", "snowy days"]},
                {"question": "What about Queens?", "must_contain": ["Queens", "snowy days"]},
                {"question": "Only for yellow taxis.", "must_contain": ["Queens", "yellow"]},
            ],
        },
        {
            "dialog_id": "conv_17",
            "category": "weather_holiday",
            "initial_question": "How many taxi trips took place on US federal holidays?",
            "follow_ups": [
                {"question": "In Manhattan.", "must_contain": ["Manhattan", "US federal holidays"]},
                {
                    "question": "What about Brooklyn?",
                    "must_contain": ["Brooklyn", "US federal holidays"],
                },
                {"question": "During evening peak.", "must_contain": ["Brooklyn", "evening peak"]},
                {
                    "question": "Break that down by service type.",
                    "must_contain": ["Brooklyn", "service type"],
                },
            ],
        },
        {
            "dialog_id": "conv_18",
            "category": "weather_holiday",
            "initial_question": "What is the average fare in Queens on dry days?",
            "follow_ups": [
                {"question": "What about rainy days?", "must_contain": ["Queens", "rainy days"]},
                {"question": "And Manhattan?", "must_contain": ["Manhattan", "rainy days"]},
                {"question": "Only for green taxis.", "must_contain": ["Manhattan", "green"]},
                {"question": "During nighttime.", "must_contain": ["Manhattan", "nighttime"]},
            ],
        },
        {
            "dialog_id": "conv_19",
            "category": "weather_holiday",
            "initial_question": "What is the total revenue of yellow taxi trips on rainy days?",
            "follow_ups": [
                {
                    "question": "What about green taxis?",
                    "must_contain": ["green", "rainy days", "total revenue"],
                },
                {
                    "question": "And on snowy days?",
                    "must_contain": ["green", "snowy days", "total revenue"],
                },
                {
                    "question": "What about average trip distance instead?",
                    "must_contain": ["green", "snowy days", "average trip distance"],
                },
                {"question": "In Brooklyn.", "must_contain": ["Brooklyn", "green", "snowy days"]},
            ],
        },
        {
            "dialog_id": "conv_20",
            "category": "weather_holiday",
            "initial_question": "How many trips started in Manhattan on holidays?",
            "follow_ups": [
                {"question": "What about weekends?", "must_contain": ["Manhattan", "weekends"]},
                {"question": "And weekdays?", "must_contain": ["Manhattan", "weekdays"]},
                {"question": "During morning peak.", "must_contain": ["Manhattan", "morning peak"]},
                {
                    "question": "Group that by payment type.",
                    "must_contain": ["Manhattan", "payment type"],
                },
            ],
        },
        # 21-25: Drill-down & multi-step refinement
        {
            "dialog_id": "conv_21",
            "category": "drill_down",
            "initial_question": "How many yellow taxi trips are in the dataset?",
            "follow_ups": [
                {"question": "Break that down by hour.", "must_contain": ["yellow", "hour"]},
                {"question": "What about green taxis?", "must_contain": ["green", "hour"]},
                {"question": "In Manhattan.", "must_contain": ["Manhattan", "green"]},
                {"question": "Only on weekdays.", "must_contain": ["Manhattan", "weekdays"]},
            ],
        },
        {
            "dialog_id": "conv_22",
            "category": "drill_down",
            "initial_question": "What is the average tip rate for trips picked up in Manhattan?",
            "follow_ups": [
                {"question": "What about Queens?", "must_contain": ["Queens", "average tip rate"]},
                {
                    "question": "Break that down by day of week.",
                    "must_contain": ["Queens", "day of week"],
                },
                {"question": "Only for yellow taxis.", "must_contain": ["Queens", "yellow"]},
                {"question": "During evening peak.", "must_contain": ["Queens", "evening peak"]},
            ],
        },
        {
            "dialog_id": "conv_23",
            "category": "drill_down",
            "initial_question": "Show top 10 pickup zones during morning peak.",
            "follow_ups": [
                {"question": "Limit to top 5.", "must_contain": ["top 5", "morning peak"]},
                {"question": "During evening peak.", "must_contain": ["top 5", "evening peak"]},
                {
                    "question": "In Manhattan.",
                    "must_contain": ["Manhattan", "top 5", "evening peak"],
                },
                {"question": "Only on rainy days.", "must_contain": ["Manhattan", "rainy days"]},
            ],
        },
        {
            "dialog_id": "conv_24",
            "category": "drill_down",
            "initial_question": "What is the pickup demand in Brooklyn during nighttime?",
            "follow_ups": [
                {"question": "What about Manhattan?", "must_contain": ["Manhattan", "nighttime"]},
                {"question": "Only on weekends.", "must_contain": ["Manhattan", "weekends"]},
                {"question": "Group that by zone.", "must_contain": ["Manhattan", "zone"]},
                {"question": "Limit to top 10.", "must_contain": ["Manhattan", "top 10"]},
            ],
        },
        {
            "dialog_id": "conv_25",
            "category": "drill_down",
            "initial_question": (
                "What is the average total amount for trips dropping off at JFK Airport?"
            ),
            "follow_ups": [
                {
                    "question": "What about LaGuardia Airport?",
                    "must_contain": ["LaGuardia Airport", "average total amount"],
                },
                {
                    "question": "Only for yellow taxis.",
                    "must_contain": ["LaGuardia Airport", "yellow"],
                },
                {"question": "On weekdays.", "must_contain": ["LaGuardia Airport", "weekdays"]},
                {
                    "question": "Break that down by hour.",
                    "must_contain": ["LaGuardia Airport", "hour"],
                },
            ],
        },
    ]

    total_follow_ups = sum(len(d["follow_ups"]) for d in dialogs)
    return {
        "version": "conversational_v1",
        "dialog_count": len(dialogs),
        "total_follow_up_turns": total_follow_ups,
        "dialogs": dialogs,
    }


def generate_and_save_conversational(
    output_path: Path = DEFAULT_CONVERSATIONAL_PATH,
) -> dict[str, Any]:
    """Generate and persist the 100-turn conversational evaluation benchmark JSON."""
    payload = build_conversational_benchmark()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "[DONE] Conversational benchmark written (%d dialogs, %d follow-up turns) -> %s",
        payload["dialog_count"],
        payload["total_follow_up_turns"],
        output_path,
    )
    return payload


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    generate_and_save_conversational()


if __name__ == "__main__":
    main()
