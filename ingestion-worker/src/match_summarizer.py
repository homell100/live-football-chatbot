"""Convert structured fixture data into natural language text."""

from shared.models import ArticleMeta, FixtureMeta, MatchEvent


def _format_event_time(event: MatchEvent) -> str:
    """Format event time including extra time if applicable."""
    if event.extra_time:
        return f"{event.minute}+{event.extra_time}'"
    return f"{event.minute}'"


def _format_goal(event: MatchEvent) -> str:
    """Format a goal event as natural language."""
    time_str = _format_event_time(event)
    if event.assist_name:
        return f"{event.player_name} scored for {event.team_name} at {time_str} (assist: {event.assist_name})."
    return f"{event.player_name} scored for {event.team_name} at {time_str}."


def _format_card(event: MatchEvent) -> str:
    """Format a card event as natural language."""
    time_str = _format_event_time(event)
    card_type = "yellow card" if "Yellow" in event.detail else "red card"
    return f"{event.player_name} ({event.team_name}) received a {card_type} at {time_str}."


def _format_substitution(event: MatchEvent) -> str:
    """Format a substitution event as natural language."""
    time_str = _format_event_time(event)
    if event.assist_name:
        return f"{event.player_name} replaced {event.assist_name} at {time_str} for {event.team_name}."
    return f"{event.player_name} came on at {time_str} for {event.team_name}."


def summarize_match(fixture: FixtureMeta) -> str:
    """Generate a text summary of a match for embedding.

    Creates a natural language match report including:
    - Match result header
    - Goals section
    - Cards section
    - Substitutions section
    """
    date_str = fixture.date.strftime("%Y-%m-%d")

    # Header
    lines = [
        f"{fixture.league_name} Match Report: {fixture.home_team} {fixture.home_score}-{fixture.away_score} {fixture.away_team} ({date_str})",
        "",
    ]

    # Categorize events
    goals = [e for e in fixture.events if e.event_type == "Goal"]
    cards = [e for e in fixture.events if e.event_type == "Card"]
    subs = [e for e in fixture.events if e.event_type == "subst"]

    # Goals section
    if goals:
        lines.append("Goals:")
        for goal in sorted(goals, key=lambda g: (g.minute, g.extra_time or 0)):
            lines.append(_format_goal(goal))
        lines.append("")

    # Cards section
    if cards:
        lines.append("Cards:")
        for card in sorted(cards, key=lambda c: (c.minute, c.extra_time or 0)):
            lines.append(_format_card(card))
        lines.append("")

    # Substitutions section
    if subs:
        lines.append("Substitutions:")
        for sub in sorted(subs, key=lambda s: (s.minute, s.extra_time or 0)):
            lines.append(_format_substitution(sub))
        lines.append("")

    # Result summary
    if fixture.home_score > fixture.away_score:
        winner = fixture.home_team
        lines.append(f"{winner} won the match at home.")
    elif fixture.away_score > fixture.home_score:
        winner = fixture.away_team
        lines.append(f"{winner} won the match away.")
    else:
        lines.append("The match ended in a draw.")

    return "\n".join(lines)


def summarize_scheduled_match(fixture: FixtureMeta) -> str:
    """Generate a preview summary for a match that hasn't started yet."""
    date_str = fixture.date.strftime("%Y-%m-%d")
    time_str = fixture.date.strftime("%H:%M UTC")

    lines = [
        f"{fixture.league_name}: {fixture.home_team} vs {fixture.away_team} — Scheduled for {date_str} at {time_str}",
        "",
        f"This match is scheduled to be played today ({date_str}).",
        f"Home team: {fixture.home_team}",
        f"Away team: {fixture.away_team}",
        f"Competition: {fixture.league_name}",
    ]
    return "\n".join(lines)


def fixture_to_scheduled_article_meta(fixture: FixtureMeta, summary: str) -> ArticleMeta:
    """Convert a scheduled fixture to ArticleMeta."""
    title = f"{fixture.home_team} vs {fixture.away_team} - {fixture.league_name} (Scheduled)"
    return ArticleMeta(
        title=title,
        url=f"api-football://fixture/{fixture.fixture_id}",
        published_at=fixture.date,
        source="api-football",
        description=f"Scheduled {fixture.league_name} match on {fixture.date.strftime('%Y-%m-%d')}",
        content=summary,
    )


def summarize_live_match(fixture: FixtureMeta) -> str:
    """Generate a real-time text snapshot of an in-progress match for embedding.

    Mirrors summarize_match() but prefixes with [LIVE] and the current minute
    so that retrieval clearly reflects the partial, evolving nature of the data.
    Events are listed exactly as they have occurred so far.
    """
    date_str = fixture.date.strftime("%Y-%m-%d")
    minute_str = f"minute {fixture.match_minute}" if fixture.match_minute else fixture.match_status

    # Build time-remaining context when real-time duration is available
    if fixture.total_duration_minutes is not None:
        remaining = fixture.time_remaining_minutes if fixture.time_remaining_minutes is not None else 0
        duration_line = (
            f"Match duration: {fixture.total_duration_minutes} minutes total. "
            f"Approximately {remaining} minute(s) remaining until full time."
        )
    else:
        duration_line = None

    lines = [
        f"[LIVE] {fixture.league_name}: {fixture.home_team} {fixture.home_score}-{fixture.away_score} "
        f"{fixture.away_team} ({minute_str}, {date_str})",
        "",
    ]
    if duration_line:
        lines.append(duration_line)
        lines.append("")

    goals = [e for e in fixture.events if e.event_type == "Goal"]
    cards = [e for e in fixture.events if e.event_type == "Card"]
    subs = [e for e in fixture.events if e.event_type == "subst"]

    if goals:
        lines.append("Goals so far:")
        for goal in sorted(goals, key=lambda g: (g.minute, g.extra_time or 0)):
            lines.append(_format_goal(goal))
        lines.append("")

    if cards:
        lines.append("Cards:")
        for card in sorted(cards, key=lambda c: (c.minute, c.extra_time or 0)):
            lines.append(_format_card(card))
        lines.append("")

    if subs:
        lines.append("Substitutions:")
        for sub in sorted(subs, key=lambda s: (s.minute, s.extra_time or 0)):
            lines.append(_format_substitution(sub))
        lines.append("")

    status_label = {
        "FT": "Match has ended (Full Time).",
        "HT": "Match is at half time.",
        "AET": "Match has ended after extra time.",
        "PEN": "Match decided by penalty shootout.",
    }.get(fixture.match_status, f"Match is in progress ({fixture.match_status}).")
    lines.append(status_label)
    return "\n".join(lines)


def fixture_to_live_article_meta(fixture: FixtureMeta, summary: str) -> ArticleMeta:
    """Convert a live fixture snapshot to ArticleMeta.

    Uses the same canonical URL as completed matches (api-football://fixture/{id})
    so live chunk point IDs (MD5 of url+chunk_index) are identical to the ones
    the completed pipeline will later write.  When the match ends and the hourly
    pipeline runs, it simply overwrites these points with final data — no
    separate cleanup required.
    """
    title = (
        f"[LIVE] {fixture.home_team} {fixture.home_score}-{fixture.away_score} "
        f"{fixture.away_team} — {fixture.league_name} (min {fixture.match_minute})"
    )
    return ArticleMeta(
        title=title,
        url=f"api-football://fixture/{fixture.fixture_id}",
        published_at=fixture.date,
        source="api-football-live",
        description=f"Live snapshot: {fixture.league_name}, status {fixture.match_status}",
        content=summary,
    )


def fixture_to_article_meta(fixture: FixtureMeta, summary: str) -> ArticleMeta:
    """Convert fixture + summary to ArticleMeta for pipeline compatibility.

    Maps:
    - title: "{home} {score} {away} - {league}"
    - url: unique ID like "api-football://fixture/{fixture_id}"
    - published_at: fixture date
    - source: "api-football"
    - content: generated summary text
    """
    title = f"{fixture.home_team} {fixture.home_score}-{fixture.away_score} {fixture.away_team} - {fixture.league_name}"
    url = f"api-football://fixture/{fixture.fixture_id}"

    return ArticleMeta(
        title=title,
        url=url,
        published_at=fixture.date,
        source="api-football",
        description=f"{fixture.league_name} match on {fixture.date.strftime('%Y-%m-%d')}",
        content=summary,
    )
