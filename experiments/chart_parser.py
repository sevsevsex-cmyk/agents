import re


CATEGORIES = [
    "очень хорошее",
    "хорошее",
    "среднее",
    "плохое",
    "очень плохое",
    "затрудняюсь ответить"
]


def enrich_charts(text: str) -> str:

    categories_pattern = r"\s+".join(
        re.escape(category)
        for category in CATEGORIES
    )

    pattern = (
        r"(?<![\d,])"
        r"(?P<values>(?:\d{1,3},\d\s+){6})"
        r"(?P<categories>" + categories_pattern + r")"
    )

    def replace_chart(match):

        values = re.findall(
            r"\d{1,3},\d",
            match.group("values")
        )

        numeric_values = [
            float(value.replace(",", "."))
            for value in values
        ]

        # Проверяем корректность распределения
        if len(values) != len(CATEGORIES):
            return match.group(0)

        if any(v < 0 or v > 100 for v in numeric_values):
            return match.group(0)

        if abs(sum(numeric_values) - 100) > 0.5:
            return match.group(0)

        structured_text = "\n".join(
            f"{category} — {value}%"
            for category, value in zip(
                CATEGORIES, values
            )
        )

        return (
            "\nРаспределение ответов респондентов:\n"
            + structured_text
            + "\n"
        )

    return re.sub(
        pattern,
        replace_chart,
        text,
        flags=re.IGNORECASE
    )