import pytest
from fastapi.testclient import TestClient
from erp.api import create_app

@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path/'test.db')) as c:
        yield c

def hdr(actor): return {'X-Actor':actor}

def test_health(client):
    assert client.get('/health').json()=={'status':'ok'}

def test_get_order(client):
    r=client.get('/orders/O100')
    assert r.status_code==200
    assert r.json()['total']==25000

def test_unknown_order(client):
    assert client.get('/orders/missing').status_code==404

def test_preview_read_only(client):
    before=client.get('/audit').json()
    first=client.get('/replenishment/NORTH')
    assert first.status_code==200
    assert first.json()==client.get('/replenishment/NORTH').json()
    assert client.get('/audit').json()==before

def test_exact_minimum(client):
    items={r['sku']:r for r in client.get('/replenishment/NORTH').json()}
    assert items['NAIL-10']['quantity']==0

def test_disabled_thresholds(client):
    items={r['sku']:r for r in client.get('/replenishment/NORTH').json()}
    assert items['TAPE-01']['reason']=='DISABLED'

def test_create_small_order(client):
    r=client.post('/orders',headers=hdr('u-sales'),json={'customer_id':'C100','request_id':'demo-1','lines':[{'sku':'NAILS','quantity':2}]})
    assert r.status_code==201
    assert r.json()['total']==1000

def test_schedule_permission(client):
    r=client.post('/orders/O100/schedule',headers=hdr('u-sales'),json={'delivery_date':'2026-12-04'})
    assert r.status_code==403

def test_unlock_clears_date(client):
    r=client.post('/orders/O101/unlock',headers=hdr('u-dispatch'))
    assert r.status_code==200
    assert r.json()['status']=='OPEN'
    assert r.json()['delivery_date'] is None

def test_receive_too_many(client):
    r=client.post('/purchase-lines/P1/receive',headers=hdr('u-receiving'),json={'quantity':100})
    assert r.status_code==409 or r.status_code==422

def test_missing_actor(client):
    assert client.post('/orders/O100/cancel').status_code==403
