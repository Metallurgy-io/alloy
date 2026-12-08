//! Parameter-tree utilities over MLX-owned arrays.
use crate::Array;
use crate::ops::{OperationError, OperationResult};
use std::collections::BTreeMap;

/// A nested tree of MLX-owned [`Array`] leaves.
#[derive(Clone)]
pub enum ArrayTree {
    /// A single MLX array leaf.
    Leaf(Array),
    /// An ordered sequence of subtrees.
    List(Vec<ArrayTree>),
    /// A sorted string-keyed map of subtrees.
    Map(BTreeMap<String, ArrayTree>),
}

impl ArrayTree {
    /// Flatten all [`Array`] leaves in deterministic pre-order traversal.
    pub fn flatten(&self) -> Vec<Array> {
        let mut out = Vec::new();
        self.flatten_into(&mut out);
        out
    }

    fn flatten_into(&self, out: &mut Vec<Array>) {
        match self {
            Self::Leaf(arr) => out.push(arr.clone()),
            Self::List(items) => {
                for item in items {
                    item.flatten_into(out);
                }
            }
            Self::Map(map) => {
                for value in map.values() {
                    value.flatten_into(out);
                }
            }
        }
    }

    /// Reconstruct a tree with the same structure as `self` from `leaves`.
    pub fn unflatten(&self, leaves: &[Array]) -> OperationResult<Self> {
        let (tree, consumed) = self.unflatten_slice(leaves)?;
        if consumed != leaves.len() {
            return Err(OperationError::InvalidInput(
                "unflatten leaf count does not match tree structure",
            ));
        }
        Ok(tree)
    }

    fn unflatten_slice(&self, leaves: &[Array]) -> OperationResult<(Self, usize)> {
        match self {
            Self::Leaf(_) => {
                let first = leaves.first().ok_or(OperationError::InvalidInput(
                    "insufficient leaves for tree unflatten",
                ))?;
                Ok((Self::Leaf(first.clone()), 1))
            }
            Self::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                let mut offset = 0;
                for item in items {
                    let (child, used) = item.unflatten_slice(&leaves[offset..])?;
                    offset += used;
                    out.push(child);
                }
                Ok((Self::List(out), offset))
            }
            Self::Map(map) => {
                let mut out = BTreeMap::new();
                let mut offset = 0;
                for (key, item) in map {
                    let (child, used) = item.unflatten_slice(&leaves[offset..])?;
                    offset += used;
                    out.insert(key.clone(), child);
                }
                Ok((Self::Map(out), offset))
            }
        }
    }

    /// Apply `f` to each leaf, preserving tree structure.
    pub fn map<F>(&self, mut f: F) -> OperationResult<Self>
    where
        F: FnMut(&Array) -> OperationResult<Array>,
    {
        self.map_ref(&mut f)
    }

    fn map_ref<F>(&self, f: &mut F) -> OperationResult<Self>
    where
        F: FnMut(&Array) -> OperationResult<Array>,
    {
        match self {
            Self::Leaf(arr) => Ok(Self::Leaf(f(arr)?)),
            Self::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(item.map_ref(f)?);
                }
                Ok(Self::List(out))
            }
            Self::Map(map) => {
                let mut out = BTreeMap::new();
                for (k, v) in map {
                    out.insert(k.clone(), v.map_ref(f)?);
                }
                Ok(Self::Map(out))
            }
        }
    }

    /// Zip two identically structured trees and apply `f` to each pair of leaves.
    pub fn zip_map<F>(&self, other: &Self, mut f: F) -> OperationResult<Self>
    where
        F: FnMut(&Array, &Array) -> OperationResult<Array>,
    {
        self.zip_map_ref(other, &mut f)
    }

    fn zip_map_ref<F>(&self, other: &Self, f: &mut F) -> OperationResult<Self>
    where
        F: FnMut(&Array, &Array) -> OperationResult<Array>,
    {
        match (self, other) {
            (Self::Leaf(a), Self::Leaf(b)) => Ok(Self::Leaf(f(a, b)?)),
            (Self::List(a), Self::List(b)) if a.len() == b.len() => {
                let mut out = Vec::with_capacity(a.len());
                for (x, y) in a.iter().zip(b.iter()) {
                    out.push(x.zip_map_ref(y, f)?);
                }
                Ok(Self::List(out))
            }
            (Self::Map(a), Self::Map(b)) if a.len() == b.len() => {
                let mut out = BTreeMap::new();
                for (k, v) in a {
                    let ov = b.get(k).ok_or(OperationError::InvalidInput(
                        "tree map keys do not match",
                    ))?;
                    out.insert(k.clone(), v.zip_map_ref(ov, f)?);
                }
                Ok(Self::Map(out))
            }
            _ => Err(OperationError::InvalidInput(
                "tree structures do not match",
            )),
        }
    }
}
