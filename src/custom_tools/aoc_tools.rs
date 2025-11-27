use rig::tool::ToolError;
use rig_derive::rig_tool;

#[rig_tool(
    description = "Get the Advent of Code Puzzle challenge prompt for a given year and day",
    params(
        year = "The year of the Advent of Code event (e.g., 2023)",
        day = "The day of the Advent of Code challenge (1-25)"
    ),
    required(year, day)
)]
pub async fn get_aoc_prompt(year: u32, day: u32) -> Result<String, ToolError> {
    let html = reqwest::get(format!("https://adventofcode.com/{year}/day/{day}"))
        .await
        .map_err(|e| ToolError::ToolCallError(Box::new(e)))?
        .text()
        .await
        .map_err(|e| ToolError::ToolCallError(Box::new(e)))?;

    let page_content = html2text::from_read(html.as_bytes(), 80)
        .map_err(|e| ToolError::ToolCallError(Box::new(e)))?;

    Ok(page_content)
}
