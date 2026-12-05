# Builder II practice — Order management and delivery lockout
**Timebox: 60 minutes | Independent mock, not an official ECI assessment**

## Scenario
A distributor needs to replace a legacy customer-order entry module. The new application must enforce quantity limits, credit exposure and delivery locks. Sales clerks create and edit orders; dispatchers manage delivery; credit managers approve exceptional credit usage.

## Interface
Seed from `data/orders.json`. Expose a REST API or documented equivalent: list/get orders; create order; replace an order's lines; schedule delivery; unlock delivery; approve a credit exception; cancel order. Use an actor identifier on every mutation and resolve the role from the seed users (do not trust a client-supplied role). Authentication infrastructure is out of scope; explicitly label this practice identity mechanism as non-production. Persist state at least for the process lifetime; SQLite is optional. Use a server-generated order ID. Dates are ISO dates and monetary values are integer cents.

## Rules
- Active customers and active products only. Each order has one customer and at least one unique product line. Each quantity is a positive whole number within the product's inclusive min/max. Unit price is taken from the catalog, not the request. Total is the sum of unit price times quantity. Reject invalid input atomically.
- Lifecycle: OPEN orders can be edited, scheduled or cancelled. Scheduling requires a delivery date on or after the seed business date and moves the order to SCHEDULED, which is locked. Only a DISPATCHER may schedule/unlock; unlocking a SCHEDULED order returns it to OPEN and clears the delivery date. CANCELLED orders are terminal. Only CLERK may create/edit/cancel; no edits or cancellations while scheduled. All roles may read orders.
- Credit exposure equals outstanding balance plus totals of other OPEN and SCHEDULED orders for the same customer plus the proposed total. Equality to the credit limit is permitted. Cancelled orders do not contribute. When editing, exclude the order's prior total. New orders that exceed credit are rejected. For an existing order, a CREDIT_MANAGER can approve a revised total by recording an exact amount; an otherwise over-limit edit may consume that one-time approval only if it matches the proposed total exactly. The approval is cleared after a successful edit, even when the edit would otherwise be within limit. It is also cleared on cancellation. Credit approval is only allowed for OPEN orders. Held customers cannot create or edit orders, regardless of approval. Do not silently create an order on a rejected request.
- Unknown IDs return a not-found error; malformed values return validation errors; unauthorized actions return a permission error; invalid state or credit violations return a conflict. Document the chosen codes. Failed operations must leave existing state unchanged.
- Each successful mutation records actor, action, order ID, and before/after status or relevant change. A read-only audit endpoint or documented log is acceptable. Do not log secrets.

## Acceptance criteria
- Valid creation and edit use authoritative catalog prices; exact quantity bounds and exact credit limits are allowed.
- Out-of-range quantities, duplicate lines, unknown products, inactive products and held customers are rejected.
- Scheduling locks an order; clerk edits/cancellation cannot bypass the lock; unauthorized unlock is rejected; authorized unlock clears delivery date.
- Credit checks account for other active orders without double-counting the order being edited. Credit approvals cannot be reused or applied to a different total.
- Invalid state changes and failed edits do not partially mutate the order or audit log.
- Tests cover a successful workflow and boundary/negative scenarios. Include setup/run/test instructions and assumptions.

## Deliverable
A working implementation, tests, README and a short demonstration. Spend the first 5–8 minutes understanding rules, then deliver core behavior incrementally. A UI, real authentication, multi-tenant deployment, payment processing and LLM calls are out of scope.

## Practice evaluation (not ECI's rubric)
Business correctness 40%; state/authorization 20%; tests and error handling 20%; run instructions and clarity 10%; AI-directed engineering and explanation 10%.

## Public documentation used for inspiration
[Spruce Unlock Order](https://help.service.ecihosting.com/SWN/Content/Spruce/unlockorder.htm), [Credit Limit Override](https://help.service.ecihosting.com/SWN/Content/Spruce/creditlimitoverride.htm). This exercise's simplified credit calculation, roles, one-time approvals, order lifecycle and sample records are fictional; they are not a claim about exact Spruce behavior.
