# Project Decision Log

## Decision 1: Use the Original UCI Dataset

**Decision:**
Use the original UCI files (`wdbc.data` and `wdbc.names`)
as the primary data source.

**Reason:**
The original files allow us to implement and demonstrate
a reproducible data preparation process, starting from
the raw data.

**Alternative rejected:**
Using the preloaded scikit-learn dataset as the primary
source would bypass our raw-to-processed workflow.

The scikit-learn dataset will only be used later for
cross-validation of our prepared data.

## Decision 2: Encode Malignant as 1

**Decision:**
Encode the diagnosis as:
- Malignant (M) = 1
- Benign (B) = 0

**Reason:**
Malignant is our positive class because missing a
malignant case is the costly classification error.

Encoding it as 1 makes the default positive-class
recall calculation measure how many malignant cases
the model correctly identifies.

**Alternative rejected:**
Using an encoding that assigns benign to 1 would make
the default positive-class recall measure benign cases
instead of malignant cases.

## Decision 3: Remove the ID column.

**Reason:**
IDs are observation identifiers, not meaningful biological measurements. Excluding them prevents the model from relying on arbitrary identification patterns.