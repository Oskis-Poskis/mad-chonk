//! Output room checks for chat requests.

use axum::http::StatusCode;

use super::ApiError;

/// Keep best-effort clamping in ordinary contexts; extended windows must fit the declared output.
pub(super) fn fit_output(
    ctx: usize,
    np: usize,
    room: usize,
    requested: f64,
) -> Result<usize, ApiError> {
    if ctx > 262144 && requested > room as f64 {
        return Err(ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "exceed_context_size_error",
            msg: format!(
                "prompt uses {np} of {ctx} tokens, requested {requested} output tokens, only {room} fit"
            ),
        });
    }
    Ok(room.min(requested as usize))
}
