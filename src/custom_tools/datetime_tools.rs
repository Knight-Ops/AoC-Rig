use rig::tool::ToolError;
use rig_derive::rig_tool;

#[rig_tool(description = "Get the current day of the week, and date in YYYY-MM-DD format")]
pub fn get_current_date() -> Result<String, ToolError> {
    let now = chrono::Local::now();
    Ok(now.format("%A, %Y-%m-%d").to_string())
}
