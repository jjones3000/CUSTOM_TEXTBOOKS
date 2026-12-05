# Builder II practice — Inventory replenishment API
**Timebox: 60 minutes | Independent mock, not an official ECI assessment**

## Background
A regional building-materials distributor is replacing a nightly legacy purchasing process. Buyers need a small API that produces explainable draft purchasing recommendations by branch and supplier. Existing stock, customer demand and incoming shipments are exported as JSON. Do not build a UI or integrate an LLM unless you have time after the core requirements.

## Input and output
Use `data/inventory.json` as the seed data. All quantities are whole base units. Dates are ISO calendar dates. Use the supplied `as_of` date for reproducibility, not the machine clock. Items are keyed by `(branch, sku)`. Supplier terms are keyed by `(supplier_id, sku)`.

Expose `GET /health` and `POST /replenishment/preview` (or a clearly documented equivalent interface). Request: `branch`, optional `supplier_id`, optional `as_of` (defaults to seed date). Respond with one decision per active item at the branch, including SKU, on-hand, eligible inbound, eligible outbound, projected availability, effective minimum, maximum, raw requested quantity, final quantity, selected supplier (if any), and machine-readable decision reason. Zero-quantity decisions must be returned as well. Order output by SKU. The preview must not mutate any input or place purchase orders.

## Business rules
1. Include only items at the requested branch; inactive items are excluded. Unknown branch or supplier is a validation error. All arithmetic is in base units.
2. Eligible outbound is the unfulfilled quantity on open customer-order lines due on or before `as_of + days_supply` (inclusive). Eligible inbound is the unreceived quantity on ordered, open purchase lines due on or before `as_of + lead_time` (inclusive). Include overdue open lines. Exclude cancelled, closed, draft and other-branch lines. Remaining quantities must not be negative. A zero lead time uses seven days. A zero days-supply value uses the current day only.
3. Projected availability is on-hand plus eligible inbound minus eligible outbound. Do not clamp negative availability. An item with both thresholds zero is excluded from ordering; if minimum is zero and maximum positive, treat the effective minimum as one. Negative thresholds or maximum below minimum are invalid data; report the item as invalid without crashing the whole preview.
4. Recommend replenishment only when projected availability is strictly below the effective minimum. The desired shelf quantity is the maximum. Raw requested quantity is the amount needed to reach that target; otherwise it is zero.
5. Supplier selection: if a supplier was requested, only that supplier may be used; otherwise use the item's preferred supplier. The supplier must be active and the supplier-item terms must be active. A blocked or missing supplier/item relationship produces a zero final quantity and explanatory reason, even if raw demand is positive. Do not silently switch suppliers.
6. For positive raw demand, the final quantity must satisfy the supplier's minimum order quantity, package size and order multiple. Round upward to the smallest whole base-unit quantity meeting all three constraints; both package size and order multiple must divide the result. The optional supplier maximum per line is a hard cap: if the required rounded quantity exceeds it, produce zero final quantity and flag manual review. Maximum inventory is a target, not a hard cap after supplier rounding. Invalid supplier terms must be reported, not cause a server crash.
7. Use a clear reason vocabulary, e.g. REPLENISH, SUFFICIENT, DISABLED_THRESHOLDS, SUPPLIER_BLOCKED, SUPPLIER_TERMS_MISSING, SUPPLIER_CAP, INVALID_DATA. Document precedence if multiple reasons apply. If no replenishment is needed, supplier checks need not run.

## Acceptance criteria
- An executable service reads the sample data and can preview one branch independently of another.
- Date cutoffs are inclusive; partial receipts and fulfillment are handled; draft/closed/cancelled rows are ignored.
- Exact minimum, zero thresholds, negative projected availability and invalid thresholds behave as specified.
- Supplier minimums, simultaneous package/multiple constraints, inactive suppliers and hard caps are enforced.
- Repeated identical requests produce identical results, without changing seed data.
- Invalid requests return a meaningful error, not an unhandled exception.
- Automated tests exercise normal and boundary scenarios. README explains installation, execution, testing, assumptions and unfinished work.

## Deliverables and time management
A runnable implementation, tests and README. Recommended checkpoints: 0–8 min requirements/plan; 8–35 min core implementation; 35–50 min tests and fixes; 50–60 min demonstration and review. Choose any language/framework; a REST API is preferred. If time runs short, document omissions rather than hiding them.

## Practice evaluation (not ECI's rubric)
Correct business rules 40%; working interface 20%; testing and edge cases 20%; clarity and reproducibility 10%; effective AI usage and explanation 10%.

## Reference and scope
Inspired by public Spruce documentation: [Purchase Order Builds](https://help.service.ecihosting.com/swn/Content/Spruce/purchase_order_builds.htm), [Item Quantity Fields](https://help.service.ecihosting.com/SWN/Content/Spruce/itemquantityfields.htm). The precise rounding, supplier cap, validation, reason codes, API contract and data are invented for this exercise. The specification above is authoritative; do not attempt to reproduce the entire ERP.
