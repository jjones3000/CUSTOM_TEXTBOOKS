from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from fastapi import FastAPI, Header, Response
from pydantic import BaseModel, Field, StrictInt
from .db import make_engine, initialize, rows
from . import inventory, orders

class Line(BaseModel):
    sku: str
    quantity: StrictInt
class Create(BaseModel):
    customer_id: str
    lines: list[Line]
    request_id: str = Field(min_length=1)
class Edit(BaseModel):
    lines: list[Line]
class Schedule(BaseModel):
    delivery_date: date
class Receive(BaseModel):
    quantity: StrictInt

def create_app(path):
    engine=make_engine(path)
    @asynccontextmanager
    async def lifespan(app):
        initialize(engine)
        yield
        engine.dispose()
    app=FastAPI(title='North Ridge ERP',lifespan=lifespan)
    @app.get('/health')
    def health(): return {'status':'ok'}
    @app.get('/replenishment/{branch}')
    def preview(branch:str,supplier_id:str|None=None):
        with engine.connect() as conn: return inventory.preview(conn,branch,supplier_id)
    @app.get('/orders/{order_id}')
    def order(order_id:str):
        with engine.connect() as conn: return orders.get(conn,order_id)
    @app.post('/orders',status_code=201)
    def create(body:Create,response:Response,x_actor:str|None=Header(default=None)):
        with engine.begin() as conn:
            result,code=orders.create(conn,x_actor,body)
            response.status_code=code
            return result
    @app.put('/orders/{order_id}/lines')
    def edit(order_id:str,body:Edit,x_actor:str|None=Header(default=None)):
        with engine.begin() as conn: return orders.edit(conn,x_actor,order_id,body.lines)
    @app.post('/orders/{order_id}/schedule')
    def schedule(order_id:str,body:Schedule,x_actor:str|None=Header(default=None)):
        with engine.begin() as conn: return orders.schedule(conn,x_actor,order_id,body.delivery_date)
    @app.post('/orders/{order_id}/unlock')
    def unlock(order_id:str,x_actor:str|None=Header(default=None)):
        with engine.begin() as conn: return orders.unlock(conn,x_actor,order_id)
    @app.post('/orders/{order_id}/cancel')
    def cancel(order_id:str,x_actor:str|None=Header(default=None)):
        with engine.begin() as conn: return orders.cancel(conn,x_actor,order_id)
    @app.post('/purchase-lines/{line_id}/receive')
    def receive(line_id:str,body:Receive,x_actor:str|None=Header(default=None)):
        with engine.begin() as conn: return inventory.receive(conn,x_actor,line_id,body.quantity)
    @app.get('/audit')
    def audit():
        with engine.connect() as conn: return rows(conn,'SELECT * FROM audit ORDER BY id')
    return app
app=create_app(Path('erp.db'))
