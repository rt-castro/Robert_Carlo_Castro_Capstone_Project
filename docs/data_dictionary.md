# Data Dictionary

This project uses the `kz.csv` dataset from the Kaggle Electronics Store Purchase History source.

Dataset source:
- [Kaggle: eCommerce Purchase History from Electronics Store](https://www.kaggle.com/datasets/mkechinov/ecommerce-purchase-history-from-electronics-store)

## Core Fields

- `event_time`: Timestamp of the customer event in UTC.
- `order_id`: Unique identifier for an order event.
- `product_id`: Unique product identifier.
- `category_id`: Numeric category identifier.
- `category_code`: Hierarchical product category path such as `electronics.tablet`.
- `brand`: Product brand name.
- `price`: Unit price of the item.
- `user_id`: Unique customer identifier.

## Project-Derived Fields

- `category_level_1`: Top-level category extracted from `category_code`.
- `category_level_2`: Second-level category extracted from `category_code`.
- `category_level_3`: Third-level category extracted from `category_code` when available.
- `event_date`: Calendar date extracted from `event_time`.
- `event_hour`: Hour extracted from `event_time`.
- `event_dayofweek`: Day-of-week extracted from `event_time`.
- `event_month`: Month extracted from `event_time`.
- `is_weekend`: Weekend indicator derived from `event_dayofweek`.
- `quantity`: Derived interaction strength based on the count of events for each user-product pair.
- `revenue`: Derived as `price * quantity` after aggregation.
- `content_text`: Combined metadata text built from category levels, `category_code`, and `brand` for the hybrid/content similarity model.

## Modeling Use Of Engineered Features

- `quantity` is the main implicit-feedback strength used by the collaborative filtering models.
- `category_level_1`, `category_level_2`, `category_level_3`, `category_code`, and `brand` are used to build the product metadata catalog.
- `content_text` is vectorized with TF-IDF and converted into a product-product similarity matrix.
- That metadata similarity is blended with item-based collaborative filtering in the hybrid recommender.
