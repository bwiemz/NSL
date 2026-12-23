/// Verification result from rejection sampling.
#[derive(Debug)]
pub struct VerifyResult {
    pub accepted_tokens: Vec<i64>,
    pub num_accepted: usize,
    pub has_bonus: bool,
}

impl VerifyResult {
    pub fn empty() -> Self {
        Self {
            accepted_tokens: Vec::new(),
            num_accepted: 0,
            has_bonus: false,
        }
    }
}
