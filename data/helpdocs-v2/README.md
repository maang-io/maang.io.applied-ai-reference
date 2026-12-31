# The larger Kestrel Bikes help centre

67 short articles for the retrieval labs (Building RAG). **All of it is fiction, written for
the course by its authors with an AI assistant.** Kestrel Bikes does not exist. The models,
prices, part numbers, error codes, recalls, phone number and partner names are invented.

The six articles of `data/helpdocs/` are here word for word (`assembly`, `ebikes`,
`orders-and-payment`, `returns`, `shipping`, `warranty`). The other 61 add detail around them
and do not change any of their facts.

This file is not an article: `deskmate.rag.corpus.load_corpus` leaves `README.md` out.

## What is in it

| Area | Articles |
|---|---|
| Products and sizing | `models-overview`, `sizing-road`, `sizing-mountain`, `sizing-city`, `sizing-kids`, `weight-limits`, `accessories-compatibility`, `spare-parts`, `product-availability`, `kids-safety` |
| Orders, payment, accounts | `orders-and-payment`, `gift-cards`, `financing`, `checkout-error-codes`, `sales-tax`, `promo-codes`, `invoices`, `account-sign-in`, `account-details`, `account-deletion`, `contact-support` |
| Shipping | `shipping`, `shipping-canada`, `shipping-alaska-hawaii`, `shipping-damage`, `tracking-and-lost-parcels`, `signature-and-delivery`, `transporting-your-bike` |
| Returns | `returns`, `returns-ebikes`, `exchanges`, `holiday-returns-2025`, `holiday-returns-2026`, `refund-methods`, `trade-in` |
| Warranty and recalls | `warranty`, `warranty-frame`, `warranty-wheels`, `warranty-suspension`, `warranty-battery`, `warranty-motor`, `warranty-claims`, `second-hand-bikes`, `serial-number`, `recall-charger-2026`, `recall-fledge-2025` |
| Electric bikes | `ebikes`, `ebike-error-codes`, `battery-models`, `battery-charging`, `battery-storage`, `battery-recycling`, `ebike-classes`, `firmware-updates` |
| Maintenance | `assembly`, `maintenance-schedule`, `tyre-pressure`, `brake-pads`, `chain-care`, `torque-settings`, `first-service` |
| Stores and services | `store-denver`, `store-portland`, `store-austin`, `workshop-services`, `kestrel-care-2025`, `kestrel-care-2026` |

## What makes it hard to search, on purpose

- **Articles that are nearly the same.** The three store pages follow one template and differ
  in a few facts (opening hours, how long an order is held, how far ahead the workshop books).
  So do the three adult size guides, and the two regional shipping pages.
- **An old article and the one that replaced it.** `kestrel-care-2025` and `kestrel-care-2026`
  give different prices and terms. `holiday-returns-2025` and `holiday-returns-2026` give
  different dates. Each has a `Last updated:` line; only the newer one says it replaces the other.
- **Tables.** Sizes, weight limits, torque settings, part numbers, error codes, prices.
- **Exact identifiers.** Part numbers (`BP-1160`, `CG-4200`), e-bike error codes (`E42`),
  checkout error codes (`PAY-117`), recall numbers (`R-2026-03`), and three number formats:
  orders `KB-` plus six digits, serial numbers `KS` plus eight digits, warranty claims `WC-`
  plus five digits.
- **Long and short articles.** From 88 words to 389.

## A warning about the earlier eval cases

`data/evals/support-v1.jsonl` was written for the six-article help centre. Some of its
`unknown` cases (the weight limit of an e-bike, the pedal torque, error E12) are answered by
this larger help centre. Do not run those cases against it without changing what they expect.
