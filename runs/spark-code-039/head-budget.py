"""Identify full vocabulary gathers following the last collapse_norm in each verify interval."""
import itertools,json,math,sqlite3,statistics,struct
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
result={}
for rank in ('head','worker'):
    with sqlite3.connect(r/'phases/trace'/(rank+'.sqlite')) as db:
        data=db.execute('SELECT s.value,k.start,k.end,k.streamId,k.gridX,k.gridY FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start').fetchall()
    groups=[]; jobs=None
    for row in data:
        name,a,b,stream,x,y=row
        if name=='rsi_prefill_begin':groups.append([])
        if name=='rsi_verify_begin':jobs=[]
        elif name=='rsi_verify_end':
            idx=max(i for i,z in enumerate(jobs) if z[0]=='_collapse_norm')
            stream=jobs[idx][3]; R=jobs[idx][4]
            seq=[z for z in jobs[idx:] if z[3]==stream]
            assert [z[0] for z in seq[:3]]==['_collapse_norm','rot_many_kernel','glinear_kernel']
            assert seq[2][4]==505
            start=3; n=1 if seq[start][0].startswith('ncclDevKernel_AllGather') else 2
            if n==2:assert [z[0] for z in seq[start:start+2]]==['dsv41_rdma_stage','dsv41_rdma_collect']
            copies=seq[start+n:start+n+2]
            assert all(z[0]=='tf_ds_copy_rows16_kernel' and z[4]==64 and z[5]==R for z in copies)
            groups[-1].append(dict(rows=R,stream_span_ms=(copies[-1][2]-seq[2][2])/1e6,
                                   kernel_ms=sum(z[2]-z[1] for z in seq[start:start+n+2])/1e6))
            jobs=None
        elif jobs is not None:jobs.append(row)
    assert len(groups)==6
    result[rank]={sp:{k:round(statistics.mean(sum(v[k] for v in groups[i]) for i in ix),5) for k in ('rows','kernel_ms','stream_span_ms')} for sp,ix in [('train',(1,2)),('transfer',(4,5))]}
def merge(xs):
    packets=[]
    for start in (0,2):
        valid=[i for i in range(start,start+2) if not math.isnan(xs[i])]
        if start==0 and math.isnan(xs[0]): val,i=0.0,-2
        elif valid: i=max(valid,key=lambda i:(xs[i],-i));val=xs[i]
        else: val,i=0.0,-1
        packet=struct.pack('<fi',val,i)
        assert len(packet)==8
        packets.append(struct.unpack('<fi',packet))
    if packets[0][1]==-2:return 0
    return max((p for p in packets if p[1]>=0),key=lambda p:(p[0],-p[1]))[1]
count=0
for xs in itertools.product([-math.inf,-1.,-0.,0.,1.,math.inf,math.nan],repeat=4):
    best=0
    for i,x in enumerate(xs):
        if x>xs[best]:best=i
    assert merge(xs)==best;count+=1
result['wire_test']=dict(rows=count,record_bytes=8,global_first_nan_sentinel=-2,invalid_shard_sentinel=-1)
write_json(r/'head-budget.json',result)
