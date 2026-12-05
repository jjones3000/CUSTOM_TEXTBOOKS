from uuid import uuid4
import json
from .db import rows, one, execute, audit
from .errors import require, actor_role
from .inventory import TODAY

def get(conn, order_id):
    order=one(conn,'SELECT id,customer_id,status,delivery_date,total FROM orders WHERE id=:id',id=order_id)
    require(order,404,'Order not found')
    order['lines']=rows(conn,'SELECT sku,quantity,unit_price FROM order_lines WHERE order_id=:id ORDER BY sku',id=order_id)
    return order

def priced_lines(conn, lines):
    require(lines,422,'No lines')
    result=[]
    for line in lines:
        product=one(conn,'SELECT * FROM products WHERE sku=:sku',sku=line.sku)
        require(product and product['active'],422,'Invalid product')
        require(product['min_qty']<=line.quantity,422,'Quantity too low')
        result.append(dict(sku=line.sku,quantity=line.quantity,unit_price=product['unit_price_cents']))
    return result

def total(lines):
    return sum(x['quantity']*x['unit_price'] for x in lines)

def credit(conn, customer_id, amount, exclude=None):
    customer=one(conn,'SELECT * FROM customers WHERE id=:id',id=customer_id)
    require(customer,404,'Customer not found')
    require(customer['active'],409,'Customer inactive')
    exposure=one(conn,"SELECT COALESCE(SUM(total),0) AS amount FROM orders WHERE customer_id=:id",id=customer_id)['amount']
    require(exposure+customer['outstanding_cents']+amount<=customer['credit_limit_cents'],409,'Credit exceeded')

def write_lines(conn, order_id, lines):
    execute(conn,'DELETE FROM order_lines WHERE order_id=:id',id=order_id)
    for line in lines:
        execute(conn,'INSERT INTO order_lines(order_id,sku,quantity,unit_price) VALUES (:id,:sku,:quantity,:unit_price)',id=order_id,**line)

def create(conn, actor, body):
    actor_role(conn,actor,'CLERK')
    lines=priced_lines(conn,body.lines)
    amount=total(lines)
    credit(conn,body.customer_id,amount)
    order_id=str(uuid4())
    payload=json.dumps(body.model_dump(),sort_keys=True)
    execute(conn,"INSERT INTO orders(id,customer_id,status,delivery_date,total,request_id,request_payload) VALUES(:id,:customer,'OPEN',NULL,:total,:key,:payload)",id=order_id,customer=body.customer_id,total=amount,key=body.request_id,payload=payload)
    write_lines(conn,order_id,lines)
    audit(conn,actor,'CREATE',order_id)
    return get(conn,order_id),201

def edit(conn,actor,order_id,lines):
    actor_role(conn,actor,'CLERK')
    order=get(conn,order_id)
    require(order['status']!='CANCELLED',409,'Order cancelled')
    priced=priced_lines(conn,lines)
    amount=total(priced)
    credit(conn,order['customer_id'],amount,exclude=order_id)
    write_lines(conn,order_id,priced)
    execute(conn,'UPDATE orders SET total=:total WHERE id=:id',total=amount,id=order_id)
    audit(conn,actor,'EDIT',order_id)
    return get(conn,order_id)

def schedule(conn,actor,order_id,delivery_date):
    actor_role(conn,actor,'DISPATCHER')
    order=get(conn,order_id)
    require(order['status']=='OPEN',409,'Order not open')
    execute(conn,"UPDATE orders SET status='SCHEDULED', delivery_date=:date WHERE id=:id",date=delivery_date.isoformat(),id=order_id)
    audit(conn,actor,'SCHEDULE',order_id)
    return get(conn,order_id)

def unlock(conn,actor,order_id):
    actor_role(conn,actor,'DISPATCHER','CLERK')
    order=get(conn,order_id)
    require(order['status']=='SCHEDULED',409,'Order not scheduled')
    execute(conn,"UPDATE orders SET status='OPEN' WHERE id=:id",id=order_id)
    audit(conn,actor,'UNLOCK',order_id)
    return get(conn,order_id)

def cancel(conn,actor,order_id):
    actor_role(conn,actor,'CLERK')
    order=get(conn,order_id)
    require(order['status']!='CANCELLED',409,'Already cancelled')
    execute(conn,"UPDATE orders SET status='CANCELLED' WHERE id=:id",id=order_id)
    audit(conn,actor,'CANCEL',order_id)
    return get(conn,order_id)
