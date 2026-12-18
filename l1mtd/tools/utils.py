import re
from collections.abc import Callable
from typing import Optional, Union, Iterable

import awkward as ak
import numpy as np
import numba as nb
import uproot
import vector

vector.register_awkward()
######################################################

FILL_VALUE = -999.
######################################################


# Extrapolates out match-checking against FILL_VALUE
def goodMatch(vec: ak.Array, test_fields: list[str]=[], **kwargs):
    mask = objmask(vec)
    if test_fields == []: test_fields = vec.fields
    for field in test_fields:
        mask = mask & (vec[field] != FILL_VALUE)
    return mask
def safeOp(op, *arrs, **kwargs):
    if len(arrs) == 0: return op
    mask = goodMatch(arrs[0], **kwargs)
    for arr in arrs[1:]: mask = mask & goodMatch(arr, **kwargs)
    return ak.where(mask, op, FILL_VALUE)

# Math
def quadsum(*arrs):
    return sum((arr**2 for arr in arrs))**0.5

# Flattens array for plotting
def flatnp(array: ak.Array):
    return ak.to_numpy(ak.flatten(array))

# Slims array down while keeping outermost structure
def innerSlim(op: Callable, iterator: Iterable):
    return ak.from_regular(ak.concatenate([
        op(i)[:, np.newaxis] for i in iterator
    ], axis=1))

# Gets boolean mask for structured arrays
def objmask(array: ak.Array, zeros_like: bool=False):
    if zeros_like: return ak.zeros_like(ak.local_index(array, axis=-1), dtype=bool)
    else: return ak.ones_like(ak.local_index(array, axis=-1), dtype=bool)

def field_regex(regfunc, sequence):
    return [item for item in sequence if regfunc(item)]
def zipFields(events: ak.Array, regex: re.Pattern, **kwargs):
    return ak.zip({
        regex.sub('', field): events[field]
        for field in field_regex(lambda field: regex.search(field) is not None, events.fields)
    }, **kwargs)

def load_uproot(files: list[str], method: str, **kwargs):
    if method == 'all-at-once':
        return uproot.concatenate({file: 'Events' for file in files})
    elif method == 'needed-at-once':
        return uproot.concatenate({file: 'Events' for file in files}, **kwargs)  # filter_name=REQUIRED_FIELDS
    else: raise NotImplementedError(f"Requested method for file-loading ({method}) isn't implemented")


def add_cut(cutflows, objectID, mask, label, bypass_singular: bool=False, bypass_group: bool=False):
    if objectID not in cutflows:
        cutflows[objectID] = {"cutidx": -1, "cutflow": [], "n_init": ak.sum(mask, axis=None)}

    if bypass_group: cut_idx = "*"
    else: cutflows[objectID]["cutidx"] += 1; cut_idx = cutflows[objectID]["cutidx"]
    if type(cut_idx) is not int or cut_idx <= 1: bypass_singular = True

    # Sequential cutflow efficiency
    cutflows[objectID]["cutflow"].append(f'{cut_idx}) N. {objectID}s {label}: {ak.sum(mask, axis=None)}, {100*ak.sum(mask, axis=None)/cutflows[objectID]["n_init"]:.2f}%')
    # Single-cut efficiency
    if not bypass_singular:
        cutflows[objectID]["cutflow"].append(f'    --> N. {objectID}s {label}: {ak.sum(mask, axis=None)}, {100*ak.sum(mask, axis=None)/cutflows[objectID]["n_init"]:.2f}%')

    return mask

def print_cutflow_(obj: list[str], title: str=''):
    if title != '':
        print('\n'+'+'*60);print(title);print('-'*60)
    for statement in obj: print(statement)
def print_cutflow(cutflows, objectID, event_level: bool=False):
    if event_level: label = 'Event-level Cutflow'
    else: label = f'{objectID} Object-level Cutflow'
    print_cutflow_(cutflows[objectID]['cutflow'], label)

@nb.njit
def nbreshape(data_array: ak.Array, shape_array: ak.Array, out_array: ak.ArrayBuilder):
    for data_event, shape_event in zip(data_array, shape_array):
        out_array.begin_list()
        for _ in shape_event:
            out_array.append(data_event)
        out_array.end_list()
    return out_array

@nb.njit
def nbminDR(vec1: ak.Array, vec2: ak.Array, minDR: float):
    newDR = ((vec1.eta - vec2.eta)**2 + (vec1.phi - vec2.phi)**2)**0.5
    return newDR, (newDR < minDR)
@nb.njit
def nbminDz(vec1: ak.Array, vec2: ak.Array, minDz: float):
    newDz = ((vec1.z - vec2.z)**2)**0.5
    return newDz, (newDz < minDz)
@nb.njit
def nb_minDIdx(array1: ak.Array, array2: ak.Array, D: Callable, badIdxs: ak.Array, out: ak.ArrayBuilder):
    for array1_event, array2_event, badIdxs_event in zip(array1, array2, badIdxs):
        out.begin_list()
        for vec1 in array1_event:
            out.begin_list()
            bestD, minIdx = FILL_VALUE, -1
            for i, vec2 in enumerate(array2_event):
                # Check if i is a badIdx
                badIdx = False
                for idx in badIdxs_event: 
                    if idx == i: badIdx = True; break
                if badIdx: continue

                # Check if D is new minimum
                D12, betterD = D(vec1, vec2, bestD)
                if betterD or bestD == FILL_VALUE:
                    bestD = D12; minIdx = i
            out.append(bestD); out.append(minIdx)
            out.end_list()
        out.end_list()
    return out
def minDIdx(array1: ak.Array, array2: ak.Array, D: Callable, badIdxs: Optional[ak.Array]=None, worstD: Optional[Callable]=None, **kwargs):
    if badIdxs is None:
        badIdxs = ak.singletons(-1*np.ones(ak.num(array2, axis=0)))
    matches = nb_minDIdx(array1, array2, D, badIdxs, ak.ArrayBuilder()).snapshot()
    Ds, Idxs = matches[..., 0], ak.values_astype(matches[..., 1], "int64")
    if worstD is not None: Idxs = ak.where(worstD(Ds), Idxs, -1)
    return Ds, Idxs

@nb.njit
def nb_getVar(array: ak.Array, idx_array: ak.Array, out: ak.ArrayBuilder):
    for array_event, idx_event in zip(array, idx_array):
        out.begin_list()
        for idx in idx_event:
            if idx != -1: out.append(array_event[idx])
            else: out.append(FILL_VALUE)
        out.end_list()
    return out
def getVar(var_array: ak.Array, idx_array: ak.Array, mask: ak.Array=None):
    var = nb_getVar(var_array, idx_array, ak.ArrayBuilder()).snapshot()
    if mask is None: mask = ak.ones_like(var, dtype=bool)
    return var[mask]

def matchArrays(array1: ak.Array, array2: ak.Array, D: Callable, badIdxs: Optional[ak.Array]=None, removeUnmatched: bool=True, array2fields: Union[dict[str, str], list[str]]={}, **kwargs):
    Ds, Idxs = minDIdx(array1, array2, D, badIdxs=badIdxs, **kwargs)
    if removeUnmatched: mask = (Idxs >= 0)
    else: mask = ak.ones_like(Idxs, dtype=bool)

    matchedArray1 = array1[mask]
    if type(array2fields) is list: array2fields = dict(zip(array2fields, array2fields))
    for array2field, array1field in array2fields.items():
        matchedArray1 = ak.with_field(
            matchedArray1, getVar(array2[array2field], Idxs, mask=mask), array1field
        )
    return matchedArray1