//! M43: Pipeline parallelism codegen — 3D rank mapping and @pipeline config.

/// 3D parallelism configuration parsed from `distribute: "dp=2, tp=4, pp=4"`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParallelismConfig {
    pub data_parallel: usize,
    pub tensor_parallel: usize,
    pub pipeline_parallel: usize,
}

/// Pipeline configuration extracted from @pipeline decorator.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub num_stages: usize,
    pub schedule_type: ScheduleType,
    pub checkpoint_stages: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScheduleType {
    OneF1B,
    GPipe,
}
