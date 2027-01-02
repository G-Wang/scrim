//! Per-step local visibility. Never renumber the shared path query or its trace.
use super::{AgentWork, Entity, Error, ObstacleFootprint, nav_err};
use crate::NavLocalFilter;
use scrim_core::Column;

pub(super) struct Groups<'a> {
    filters: Option<&'a Column<NavLocalFilter>>,
    slots: [Option<usize>; 32],
    pub(super) subsets: Vec<Vec<ObstacleFootprint>>,
}

impl<'a> Groups<'a> {
    pub(super) fn new(filters: Option<&'a Column<NavLocalFilter>>) -> Result<Self, Error> {
        if let Some(column) = filters {
            for (ent, f) in column.iter() {
                if f.agent_group >= 32 {
                    return Err(nav_err(format!(
                        "entity {}:{} NavLocalFilter.agent_group={} must be in [0, 31]",
                        ent.index, ent.generation, f.agent_group
                    )));
                }
            }
        }
        Ok(Self {
            filters,
            slots: [None; 32],
            subsets: Vec::new(),
        })
    }

    fn group(&self, agent: Entity) -> usize {
        self.filters
            .and_then(|c| c.get(agent))
            .map_or(0, |f| f.agent_group as usize)
    }

    // An absent slot uses the unmodified canonical list and its original index.
    pub(super) fn slot(&self, agent: Entity) -> Option<usize> {
        if self.subsets.is_empty() {
            return None;
        }
        self.slots[self.group(agent)]
    }

    pub(super) fn prepare(
        &mut self,
        agents: &[AgentWork],
        obstacles: &[(Entity, ObstacleFootprint)],
    ) {
        let Some(filters) = self.filters.filter(|c| !c.is_empty()) else {
            return;
        };
        let mask = |(ent, obs): &(Entity, ObstacleFootprint)| {
            if obs.blocks_path {
                u32::MAX
            } else {
                filters.get(*ent).map_or(u32::MAX, |f| f.affected_groups)
            }
        };
        let mut pending = agents
            .iter()
            .fold(0u32, |bits, a| bits | (1 << self.group(a.entity)));
        // Only groups missing an active local obstacle need a separate scan.
        pending &= obstacles.iter().fold(0u32, |bits, o| bits | !mask(o));
        while pending != 0 {
            // Groups with the same answer for every obstacle share one ordered
            // slice and index. At most 32 slices, independent of agent count.
            let bit = 1u32 << pending.trailing_zeros();
            let mut same = pending;
            let mut items = Vec::new();
            for o in obstacles {
                let affected = mask(o);
                if affected & bit != 0 {
                    same &= affected;
                    items.push(o.1);
                } else {
                    same &= !affected;
                }
            }
            pending &= !same;
            while same != 0 {
                self.slots[same.trailing_zeros() as usize] = Some(self.subsets.len());
                same &= same - 1;
            }
            self.subsets.push(items);
        }
    }
}
