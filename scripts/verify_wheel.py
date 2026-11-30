"""Verify an installed wheel in an isolated Python consumer, without source imports."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

CONSUMER = r"""
import hashlib, json, zipfile
from pathlib import Path
import numpy as np
import processsupport
from processsupport.support import composite
from processsupport.reconciliation import reconcile
from processsupport.transport import SupportTransportRegressor
wheel=Path(__import__('sys').argv[1])
package=Path(processsupport.__file__).parent
assert 'site-packages' in str(package).lower(), package
checked=[]
with zipfile.ZipFile(wheel) as archive:
    for name in archive.namelist():
        if name.startswith('processsupport/') and name.endswith('.py'):
            actual=package/name.split('/',1)[1]
            assert actual.read_bytes()==archive.read(name), name
            checked.append(name)
grade=composite([1,3],[1,3],unit='%',basis='dry-solids',weight_basis='mass',row_ids=['a','b'])
assert grade.value==2.5
balance=reconcile([10,4,5],np.eye(3),[[1,-1,-1]],[0])
np.testing.assert_allclose(balance.value,[29/3,13/3,16/3],atol=1e-10)
rng=np.random.default_rng(8801)
series=rng.normal(size=(42,2)); x=np.stack([series[2-lag:42-lag] for lag in range(3)],axis=1)
truth=np.array([.6,.3,.1]); u=np.einsum('l,nlp->np',truth,x)
y=np.column_stack([np.ones(40),u])@np.array([[100,30,70],[10,3,7],[3,1,2.]])
kwargs=dict(support=np.eye(40),observation_sigma=np.ones_like(y),regime_ids=['ore-a']*40,
            train_indices=np.arange(40),balance_matrix=[[1,-1,-1]],balance_target=np.zeros((40,1)),balance_sigma=np.ones((40,1))*5,
            observation_ids=[f'oracle-{i}' for i in range(40)],source_ids=['authored-clean-consumer'],
            feature_names=['hardness','feed'],feature_units=['index','t/h'],
            output_names=['feed','concentrate','tailings'],output_units=['t/h']*3)
model=SupportTransportRegressor(ridge=0,smoothness=0).fit(x,y,**kwargs)
prediction=model.predict(x,support=np.eye(40),regime_ids=['ore-a']*40).value
error=float(np.max(np.abs(prediction-y))); assert error<1e-4
state=json.loads(json.dumps(model.to_dict(),allow_nan=False))
restored=SupportTransportRegressor.from_dict(state)
np.testing.assert_array_equal(restored.predict(x,support=np.eye(40),regime_ids=['ore-a']*40).value,prediction)
print(json.dumps(dict(version=processsupport.__version__,module_path=str(package),wheel_path=str(wheel),
    wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),verified_modules=len(checked),
    composite=grade.value,reconciled=balance.value.tolist(),transport_max_abs_error=error,
    kernel_max_abs_error=float(np.max(np.abs(model.kernels_[0]-truth))),
    serialized_state_roundtrip='identical',physical_interpretation='diagnostics-pending-no-plant-claim')))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    result = subprocess.run(
        [sys.executable, "-I", "-c", CONSUMER, str(args.wheel.resolve())],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        print(result.stderr, file=sys.stderr)
        return result.returncode
    data = json.loads(result.stdout)
    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
