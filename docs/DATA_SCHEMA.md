# Dataset schema

Training data is supplied locally as an Excel workbook (`.xlsx`). The default
path is `data/ParsOFF.xlsx`.

| Column | Required | Description |
|---|---:|---|
| `comment` | Yes | Persian comment text. |
| `label` | Yes | `Neutral` / `Offensive`, or numeric `0` / `1`. |

Label mapping is `Neutral = 0` and `Offensive = 1`. Rows with missing comment
or label values are removed. Empty comments are removed. Unknown labels cause
a validation error rather than being silently discarded.

The project archive does not include the ParsOFF dataset. Confirm its source,
privacy constraints, and redistribution rights before using or sharing it.
