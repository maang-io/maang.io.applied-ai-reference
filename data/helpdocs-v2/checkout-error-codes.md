# Checkout error codes

Last updated: 2026-07-17

If a payment fails, the checkout page shows a code that starts with PAY. No order is created when a payment fails, and nothing is charged.

| Code | Meaning | What to do |
|---|---|---|
| PAY-102 | Card declined by your bank | Try again, use another card, or call your bank. We are not told the reason. |
| PAY-117 | Billing address does not match | Enter the billing address exactly as it appears on your card statement. |
| PAY-203 | Verification timed out | Your bank asked you to approve the payment and got no answer in time. Try again and approve it in your banking app. |
| PAY-240 | Card expired | Use a card with a later expiry date. |
| PAY-310 | Gift card balance too low | Add a second payment method for the rest of the amount. |
| PAY-404 | Financing application not approved | Choose another payment method. Tandem Credit emails you the reason. |

## A pending charge after a failed payment

Your bank may show a pending charge for a failed payment. It is a hold, not a payment, and your bank removes it, usually within 3 to 5 business days.
