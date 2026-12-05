from datetime import date, timedelta
from math import ceil
from .db import rows, one, execute, audit
from .errors import require, actor_role

TODAY = date(2026,12,2)

def preview(conn, branch, supplier_id=None):
    require(one(conn,'SELECT branch FROM items WHERE branch=:branch LIMIT 1',branch=branch),404,'Unknown branch')
    if supplier_id:
        require(one(conn,'SELECT id FROM suppliers WHERE id=:id',id=supplier_id),404,'Unknown supplier')
    result=[]
    for item in rows(conn,'SELECT * FROM items WHERE branch=:branch AND active=1 ORDER BY sku',branch=branch):
        sku=item['sku']
        lead=item['lead_time']
        in_end=(TODAY+timedelta(days=lead)).isoformat()
        out_end=(TODAY+timedelta(days=item['days_supply'])).isoformat()
        incoming=rows(conn,"SELECT * FROM purchase_lines WHERE sku=:sku AND branch=:branch AND due < :end AND status IN ('ORDERED','DRAFT')",sku=sku,branch=branch,end=in_end)
        outgoing=rows(conn,"SELECT * FROM customer_lines WHERE sku=:sku AND status='OPEN' AND due <= :end",sku=sku,end=out_end)
        inbound=sum(max(0,r['quantity']-r['received']) for r in incoming)
        outbound=sum(max(0,r['quantity']-r['fulfilled']) for r in outgoing)
        projected=item['on_hand']+inbound-outbound
        minimum=item['minimum']; maximum=item['maximum']
        decision=dict(sku=sku,projected=projected,raw=0,quantity=0,reason='SUFFICIENT')
        if minimum<0 or maximum<minimum:
            decision['reason']='INVALID'
        elif projected<=minimum:
            raw=max(0,maximum-projected)
            decision['raw']=raw
            vendor=supplier_id or item['preferred_supplier']
            terms=one(conn,'SELECT * FROM supplier_terms WHERE supplier_id=:vendor AND sku=:sku',vendor=vendor,sku=sku)
            supplier=one(conn,'SELECT * FROM suppliers WHERE id=:id',id=vendor)
            if not terms or not supplier:
                decision['reason']='BLOCKED'
            else:
                step=terms['package_size']
                if step<=0 or terms['order_multiple']<=0:
                    decision['reason']='INVALID'
                else:
                    quantity=ceil(max(raw,terms['minimum_order'])/step)*step
                    decision.update(quantity=quantity,reason='REPLENISH')
        result.append(decision)
    return result

def receive(conn, actor, line_id, quantity):
    actor_role(conn,actor,'RECEIVER')
    line=one(conn,'SELECT * FROM purchase_lines WHERE id=:id',id=line_id)
    require(line,404,'Unknown purchase line')
    require(line['status']=='ORDERED',409,'Not ordered')
    require(quantity>0,422,'Quantity must be positive')
    new_received=line['received']+quantity
    status='CLOSED' if new_received==line['quantity'] else 'ORDERED'
    execute(conn,'UPDATE purchase_lines SET received=:q,status=:status WHERE id=:id',q=new_received,status=status,id=line_id)
    execute(conn,'UPDATE items SET on_hand=on_hand+:q WHERE sku=:sku',q=quantity,sku=line['sku'])
    audit(conn,actor,'RECEIVE',line_id)
    return one(conn,'SELECT * FROM purchase_lines WHERE id=:id',id=line_id)
