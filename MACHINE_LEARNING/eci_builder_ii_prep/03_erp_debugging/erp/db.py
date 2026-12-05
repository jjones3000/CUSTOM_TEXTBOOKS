from sqlalchemy import create_engine, text
from pathlib import Path
import json

SEED = Path(__file__).resolve().parent.parent / 'data' / 'seed.json'
SCHEMA = [
 "CREATE TABLE items(branch TEXT, sku TEXT, on_hand INTEGER, minimum INTEGER, maximum INTEGER, lead_time INTEGER, days_supply INTEGER, preferred_supplier TEXT, active INTEGER, PRIMARY KEY(branch,sku))",
 "CREATE TABLE suppliers(id TEXT PRIMARY KEY, name TEXT, active INTEGER)",
 "CREATE TABLE supplier_terms(supplier_id TEXT, sku TEXT, minimum_order INTEGER, package_size INTEGER, order_multiple INTEGER, maximum_order INTEGER, active INTEGER, PRIMARY KEY(supplier_id,sku))",
 "CREATE TABLE purchase_lines(id TEXT PRIMARY KEY, sku TEXT, branch TEXT, status TEXT, due TEXT, quantity INTEGER, received INTEGER)",
 "CREATE TABLE customer_lines(id TEXT PRIMARY KEY, sku TEXT, branch TEXT, status TEXT, due TEXT, quantity INTEGER, fulfilled INTEGER)",
 "CREATE TABLE users(id TEXT PRIMARY KEY, role TEXT)",
 "CREATE TABLE customers(id TEXT PRIMARY KEY, active INTEGER, held INTEGER, credit_limit_cents INTEGER, outstanding_cents INTEGER)",
 "CREATE TABLE products(sku TEXT PRIMARY KEY, active INTEGER, min_qty INTEGER, max_qty INTEGER, unit_price_cents INTEGER)",
 "CREATE TABLE orders(id TEXT PRIMARY KEY, customer_id TEXT, status TEXT, delivery_date TEXT, total INTEGER, request_id TEXT, request_payload TEXT)",
 "CREATE TABLE order_lines(order_id TEXT, sku TEXT, quantity INTEGER, unit_price INTEGER, PRIMARY KEY(order_id,sku))",
 "CREATE TABLE audit(id INTEGER PRIMARY KEY AUTOINCREMENT, actor TEXT, action TEXT, entity_id TEXT)"
]

def make_engine(path):
    return create_engine('sqlite:///' + str(path), connect_args={'check_same_thread':False})

def rows(conn, sql, **params):
    return [dict(r) for r in conn.execute(text(sql), params).mappings()]

def one(conn, sql, **params):
    result = rows(conn, sql, **params)
    return result[0] if result else None

def execute(conn, sql, **params):
    return conn.execute(text(sql), params)

def initialize(engine):
    seed = json.loads(SEED.read_text())
    with engine.begin() as conn:
        if one(conn,"SELECT name FROM sqlite_master WHERE name='items'"):
            return
        for ddl in SCHEMA:
            execute(conn,ddl)
        for table, records in seed.items():
            if not records:
                continue
            keys=list(records[0])
            conn.execute(text(f"INSERT INTO {table} ({','.join(keys)}) VALUES ({','.join(':'+k for k in keys)})"),records)

def audit(conn, actor, action, entity_id):
    execute(conn,'INSERT INTO audit(actor,action,entity_id) VALUES (:actor,:action,:entity_id)',actor=actor,action=action,entity_id=entity_id)
