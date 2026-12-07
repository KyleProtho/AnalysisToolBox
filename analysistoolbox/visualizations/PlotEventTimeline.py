# Load packages
import textwrap
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

# Declare function
def PlotEventTimeline(dataframe,
                      date_column_name,
                      label_column_name,
                      description_column_name=None,
                      category_column_name=None,
                      date_label_column_name=None,
                      end_date_column_name=None,
                      emphasis_column_name=None,
                      tier_column_name=None,
                      alignment_column_name=None,
                      # Color arguments
                      dict_of_category_colors=None,
                      default_event_color="#1d1d1f",
                      text_color="#1d1d1f",
                      muted_text_color="#6e6e73",
                      light_text_color="#a1a1a6",
                      rule_color="#d2d2d7",
                      show_legend=True,
                      # Axis arguments
                      list_of_axis_breakpoints=None,
                      list_of_axis_tick_values=None,
                      axis_note=None,
                      axis_y_position=None,
                      list_of_tier_heights=(0.045, 0.13, 0.215),
                      minimum_label_spacing=0.07,
                      # Text formatting arguments
                      title_for_plot=None,
                      subtitle_for_plot=None,
                      caption_for_plot=None,
                      data_source_for_plot=None,
                      font_family=None,
                      event_text_wrap_width=28,
                      date_font_size=10.5,
                      label_font_size=12.5,
                      description_font_size=10.5,
                      # Footer arguments
                      list_of_footer_panels=None,
                      footer_stats_title=None,
                      list_of_footer_stats=None,
                      footer_stats_color=None,
                      footer_text_wrap_width=42,
                      # Plot formatting arguments
                      figure_size=(20, 14),
                      # Plot saving arguments
                      filepath_to_save_plot=None,
                      dpi=200):
    """
    Plot an annotated, editorial-style timeline of events from a DataFrame.

    This function draws a horizontal timeline where each row of a DataFrame
    becomes a dated event: a dot on the axis, a stem, and a stacked text block
    with a date label, a headline, and an optional description. The design is
    deliberately quiet: nearly everything is gray, and color is reserved for
    event categories you choose to highlight (for example, "Payment" in navy
    and "Litigation" in orange). Events can sit above or below the axis at
    several heights, be emphasized with a larger dot and colored stem, or span
    a date range as a shaded band.

    Long histories often have quiet early years and crowded recent ones. The
    optional piecewise axis compression lets you give recent periods more
    horizontal room while still showing the full span. An optional footer adds
    a row of short "theme" panels and a row of headline statistics, so the
    chart can carry its own takeaway.

    Event timelines are useful for:
      * Health Policy: Tracing how a ratings or payment program changed over
        decades, and where litigation or rulemaking now stands.
      * Intelligence Analysis: Laying out a chronology of key events leading up
        to an incident.
      * Epidemiology: Marking interventions (lockdowns, vaccine approvals)
        along the course of an outbreak.
      * Healthcare: Summarizing a patient's or facility's history of major
        clinical or regulatory events.
      * Finance: Annotating mergers, rate changes, or earnings surprises over a
        company's history.
      * Operations: Documenting incidents, releases, and process changes for a
        post-mortem.
      * Project Management: Showing milestones and phases for a stakeholder
        briefing.

    Teaching Note
    -------------
    A timeline is an argument about sequence and causation, not just a list of
    dates. Readers infer that what comes after was shaped by what came before,
    so the analyst's choices about which events to include, which to emphasize,
    and how to color them carry real interpretive weight. Restricting color to
    a few meaningful categories lets the reader see patterns at a glance (for
    example, that litigation clusters in the most recent years) instead of
    decoding a rainbow legend.

    Time scale is a second, easily overlooked choice. A linear axis is honest
    about elapsed time but can bury a dense recent period under empty early
    years. Compressing the axis is a legitimate way to allocate attention, but
    because it distorts distance it should always be disclosed on the chart
    itself (use ``axis_note``). Finally, pairing the chronology with a few
    theme panels and baseline statistics turns a sequence of facts into a
    finding: the reader leaves knowing not only what happened, but where
    things stand now.

    Parameters
    ----------
    dataframe : pd.DataFrame
        The pandas DataFrame containing one row per event.
    date_column_name : str
        The name of the column with each event's date. Values can be numbers
        (e.g. 2024 or 2024.5 as a fractional year) or datetimes / date strings.
    label_column_name : str
        The name of the column with each event's short headline.
    description_column_name : str, optional
        The name of the column with longer descriptive text shown under the
        headline. Text without explicit line breaks is wrapped at
        ``event_text_wrap_width`` characters. Defaults to None.
    category_column_name : str, optional
        The name of the column used to color events. Categories are matched to
        ``dict_of_category_colors``. Defaults to None.
    date_label_column_name : str, optional
        The name of a column with custom date text (e.g. "Apr 2026"). If None,
        numeric dates are shown as the whole year and datetimes as "Mon YYYY".
        Defaults to None.
    end_date_column_name : str, optional
        The name of a column with end dates. Rows with an end date are drawn as
        a shaded band spanning the date range instead of a single dot.
        Defaults to None.
    emphasis_column_name : str, optional
        The name of a boolean column. Emphasized events get a larger dot and a
        stem in the category color. Defaults to None.
    tier_column_name : str, optional
        The name of a column of signed integers that places each event: 1, 2, 3
        are increasingly high above the axis and -1, -2, -3 increasingly far
        below. If None, tiers are assigned automatically to avoid overlaps.
        Defaults to None.
    alignment_column_name : str, optional
        The name of a column with "left" or "right" to set which side of the
        stem the text sits on. If None, text is left-aligned except near the
        right edge. Defaults to None.
    dict_of_category_colors : dict, optional
        A dictionary mapping category names to hex colors. Categories not in
        the dictionary use ``default_event_color``. The dictionary order sets
        the legend order. Defaults to None.
    default_event_color : str, optional
        The color for events with no category color. Defaults to "#1d1d1f".
    text_color : str, optional
        The color for titles and headlines. Defaults to "#1d1d1f".
    muted_text_color : str, optional
        The color for subtitles and descriptions. Defaults to "#6e6e73".
    light_text_color : str, optional
        The color for axis tick labels, notes, and the caption.
        Defaults to "#a1a1a6".
    rule_color : str, optional
        The color for the axis line, ticks, stems, and divider lines.
        Defaults to "#d2d2d7".
    show_legend : bool, optional
        Whether to show a legend of category colors at the top right. Only
        drawn when ``dict_of_category_colors`` is provided. Defaults to True.
    list_of_axis_breakpoints : list of tuple, optional
        A list of (date, position) pairs that defines a piecewise-linear time
        scale, where position runs from 0 (left end of the axis) to 1 (right
        end). For example, [(1996, 0), (2011, 0.2), (2020, 0.5), (2028, 1)]
        squeezes 1996-2011 into the first fifth of the axis. If None, the
        axis is linear over the range of the data. Defaults to None.
    list_of_axis_tick_values : list, optional
        The dates at which to draw tick marks and labels. If None, ticks are
        chosen automatically so labels do not collide. Defaults to None.
    axis_note : str, optional
        A short italic note drawn just above the axis, centered on the first
        axis segment (e.g. "scale compressed before 2011"). Defaults to None.
    axis_y_position : float, optional
        The vertical position of the axis as a fraction of the figure height.
        If None, 0.56 is used when a footer is drawn and 0.5 otherwise.
        Defaults to None.
    list_of_tier_heights : tuple of float, optional
        The stem heights, as fractions of the figure height, for tiers 1, 2,
        3, and so on. Defaults to (0.045, 0.13, 0.215).
    minimum_label_spacing : float, optional
        When tiers are assigned automatically, the minimum horizontal gap (as
        a fraction of the figure width) between two events on the same tier.
        Defaults to 0.07.
    title_for_plot : str, optional
        The title text at the top left of the figure. Defaults to None.
    subtitle_for_plot : str, optional
        The subtitle text displayed under the title. Defaults to None.
    caption_for_plot : str, optional
        A note displayed at the bottom of the figure. Defaults to None.
    data_source_for_plot : str, optional
        Text identifying the data sources, shown at the bottom of the figure
        before the caption. Defaults to None.
    font_family : str, optional
        A font family name (e.g. "Inter"). Matching system fonts are registered
        with matplotlib and used for this plot only. If None, matplotlib's
        current default font is used. Defaults to None.
    event_text_wrap_width : int, optional
        The character width at which event descriptions without explicit
        line breaks are wrapped. Defaults to 28.
    date_font_size : float, optional
        The font size for each event's date label. Defaults to 10.5.
    label_font_size : float, optional
        The font size for each event's headline. Defaults to 12.5.
    description_font_size : float, optional
        The font size for each event's description. Defaults to 10.5.
    list_of_footer_panels : list of dict, optional
        Short theme panels drawn in columns below the timeline. Each dict has
        a "title" and a "text" key. Defaults to None.
    footer_stats_title : str, optional
        A heading for the footer statistics row. Defaults to None.
    list_of_footer_stats : list of tuple, optional
        Headline numbers drawn at the bottom right, as (value, label) pairs,
        e.g. [("3.99", "average rating"), ("15", "five-star contracts")].
        Defaults to None.
    footer_stats_color : str, optional
        The color of the footer statistic values. If None, the first color in
        ``dict_of_category_colors`` is used, or ``text_color`` if there is
        none. Defaults to None.
    footer_text_wrap_width : int, optional
        The character width at which footer panel text without explicit line
        breaks is wrapped. Defaults to 42.
    figure_size : tuple, optional
        The (width, height) of the figure in inches. The default layout and
        font sizes are tuned for (20, 14). Defaults to (20, 14).
    filepath_to_save_plot : str, optional
        The local path (ending in .png or .jpg) where the plot should be
        exported. If None, the file is not saved. Defaults to None.
    dpi : int, optional
        The resolution used when saving the plot. Defaults to 200.

    Returns
    -------
    None
        The function displays the timeline using matplotlib and optionally
        saves it to disk.

    Examples
    --------
    # Project Management: Product milestones with automatic layout
    import pandas as pd
    milestones_df = pd.DataFrame({
        'Date': pd.to_datetime(['2025-01-15', '2025-03-01', '2025-05-20',
                                '2025-08-01', '2025-11-10']),
        'Milestone': ['Kickoff', 'Design sign-off', 'Beta release',
                      'Security audit', 'General availability'],
        'Detail': ['Team staffed and charter approved', 'Final UX approved',
                   '500 pilot users', 'Two findings, both fixed',
                   'Launched in three regions'],
        'Type': ['Planning', 'Planning', 'Release', 'Risk', 'Release'],
    })
    PlotEventTimeline(
        milestones_df, 'Date', 'Milestone',
        description_column_name='Detail',
        category_column_name='Type',
        dict_of_category_colors={'Release': '#1f4e8c', 'Risk': '#c2410c'},
        title_for_plot="Platform launch, 2025",
        figure_size=(14, 8)
    )

    # Health Policy: A long history with a compressed early period,
    # theme panels, and baseline statistics
    PlotEventTimeline(
        policy_df, 'Year', 'Headline',
        description_column_name='Detail',
        category_column_name='Category',
        tier_column_name='Tier',
        emphasis_column_name='Emphasize',
        dict_of_category_colors={'Payment': '#1f4e8c',
                                 'Litigation': '#c2410c',
                                 'Measurement & methodology': '#1d1d1f'},
        list_of_axis_breakpoints=[(1996, 0), (2011, 0.21), (2020, 0.5), (2027.9, 1)],
        axis_note="scale compressed before 2011",
        list_of_footer_panels=[{'title': 'Money keeps growing',
                                'text': 'Bonus spending rose from $3.0B to $13.4B.'}],
        footer_stats_title="2027 baseline",
        list_of_footer_stats=[('3.99', 'average rating'), ('15', 'five-star contracts')],
        title_for_plot="CMS Star Ratings, 1996-2027",
        font_family="Inter",
        filepath_to_save_plot="star_ratings_timeline.png"
    )
    """

    # Check that the required columns exist
    for column in [date_column_name, label_column_name, description_column_name,
                   category_column_name, date_label_column_name, end_date_column_name,
                   emphasis_column_name, tier_column_name, alignment_column_name]:
        if column is not None and column not in dataframe.columns:
            raise ValueError("Column '" + str(column) + "' was not found in the dataframe.")
    if len(dataframe) == 0:
        raise ValueError("The dataframe must contain at least one event.")

    # Ensure that the filepath ends with '.png' or '.jpg'
    if filepath_to_save_plot is not None:
        if not filepath_to_save_plot.endswith('.png') and not filepath_to_save_plot.endswith('.jpg'):
            raise ValueError("The filepath to save the plot must end with '.png' or '.jpg'.")

    # Convert a date (number, string, or datetime) to a fractional year
    def _to_year(value):
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
            return float(value)
        timestamp = pd.Timestamp(value)
        days_in_year = 366 if timestamp.is_leap_year else 365
        return timestamp.year + (timestamp.dayofyear - 1 + timestamp.hour / 24) / days_in_year

    # Build a working copy of the events, sorted by date
    events = dataframe.copy()
    events["_year"] = [_to_year(v) for v in events[date_column_name]]
    if end_date_column_name is not None:
        events["_end_year"] = [np.nan if pd.isna(v) else _to_year(v) for v in events[end_date_column_name]]
    else:
        events["_end_year"] = np.nan
    events = events.sort_values("_year", kind="stable").reset_index(drop=True)

    # Set up the time scale, mapping years to axis positions between 0 and 1
    axis_left, axis_right = 0.04, 0.96
    if list_of_axis_breakpoints is not None:
        breakpoints = sorted([(_to_year(d), float(p)) for d, p in list_of_axis_breakpoints])
        break_years = [b[0] for b in breakpoints]
        break_positions = [b[1] for b in breakpoints]
    else:
        last_year = np.nanmax([events["_year"].max(), events["_end_year"].max()])
        span = max(last_year - events["_year"].min(), 1.0)
        break_years = [events["_year"].min() - span * 0.02, last_year + span * 0.04]
        break_positions = [0.0, 1.0]

    def X(year):
        return axis_left + (axis_right - axis_left) * float(np.interp(_to_year(year), break_years, break_positions))

    # Decide where the axis sits
    has_footer = bool(list_of_footer_panels) or bool(list_of_footer_stats)
    if axis_y_position is None:
        axis_y_position = 0.56 if has_footer else 0.5
    AY = axis_y_position

    # Look up colors for each event
    if dict_of_category_colors is None:
        dict_of_category_colors = {}

    def _color_for(row):
        if category_column_name is None:
            return default_event_color
        return dict_of_category_colors.get(row[category_column_name], default_event_color)

    # Default date labels
    def _date_label_for(row):
        if date_label_column_name is not None and not pd.isna(row[date_label_column_name]):
            return str(row[date_label_column_name])
        raw = row[date_column_name]
        if isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(raw, bool):
            start = str(int(np.floor(raw)))
        else:
            start = pd.Timestamp(raw).strftime("%b %Y")
        if not pd.isna(row["_end_year"]):
            end_raw = row[end_date_column_name]
            if isinstance(end_raw, (int, float, np.integer, np.floating)):
                end = str(int(np.floor(end_raw)))
            else:
                end = pd.Timestamp(end_raw).strftime("%b %Y")
            return start + "–" + end
        return start

    # Wrap text that has no explicit line breaks
    def _wrap(text, width):
        if text is None or (not isinstance(text, str) and pd.isna(text)):
            return ""
        text = str(text)
        if "\n" in text or width is None:
            return text
        return textwrap.fill(text, width, break_long_words=False)

    # Assign tiers automatically, if not provided, so labels on the same tier don't collide
    if tier_column_name is not None:
        tiers = [int(t) for t in events[tier_column_name]]
    else:
        tier_order = []
        for level in range(1, len(list_of_tier_heights) + 1):
            tier_order += [level, -level]
        last_x_on_tier = {}
        tiers = []
        for i, row in events.iterrows():
            x = X(row["_year"])
            chosen = None
            for tier in tier_order:
                if x - last_x_on_tier.get(tier, -1.0) >= minimum_label_spacing:
                    chosen = tier
                    break
            if chosen is None:
                chosen = min(tier_order, key=lambda t: last_x_on_tier.get(t, -1.0))
            # Alternate sides so the layout stays balanced
            if i > 0 and chosen == tiers[-1]:
                for tier in tier_order:
                    if tier != tiers[-1] and x - last_x_on_tier.get(tier, -1.0) >= minimum_label_spacing:
                        chosen = tier
                        break
            last_x_on_tier[chosen] = x
            tiers.append(chosen)

    # Register a font family, if requested
    rc_params = {}
    if font_family is not None:
        for font_file in font_manager.findSystemFonts():
            if font_family.replace(" ", "").lower() in font_file.replace(" ", "").lower():
                try:
                    font_manager.fontManager.addfont(font_file)
                except Exception:
                    pass
        rc_params["font.family"] = font_family

    with plt.rc_context(rc_params):
        # Create a blank full-figure canvas in figure-fraction coordinates
        fig = plt.figure(figsize=figure_size)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        renderer = fig.canvas.get_renderer()

        def _height_of(text_artist):
            bbox = text_artist.get_window_extent(renderer=renderer).transformed(ax.transData.inverted())
            return bbox.height

        # Title and subtitle
        subtitle_y = 0.965
        if title_for_plot is not None:
            title_text = ax.text(axis_left, 0.965, title_for_plot, fontsize=26, weight="bold",
                                 color=text_color, va="top")
            subtitle_y = 0.965 - _height_of(title_text) - 0.01
        if subtitle_for_plot is not None:
            ax.text(axis_left, subtitle_y, subtitle_for_plot, fontsize=14, color=muted_text_color, va="top")

        # Legend of category colors, laid out right to left from the right margin
        if show_legend and len(dict_of_category_colors) > 0:
            legend_widths = []
            for category in dict_of_category_colors:
                t = ax.text(0, 0, str(category), fontsize=11)
                legend_widths.append(t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted()).width)
                t.remove()
            total_width = sum(w + 0.008 + 0.018 for w in legend_widths)
            legend_x = axis_right - total_width
            for (category, color), width in zip(dict_of_category_colors.items(), legend_widths):
                ax.scatter([legend_x], [0.948], s=60, color=color, zorder=3)
                ax.text(legend_x + 0.008, 0.948, str(category), fontsize=11, color=muted_text_color, va="center")
                legend_x += width + 0.008 + 0.018

        # Axis line
        ax.plot([axis_left - 0.01, axis_right + 0.01], [AY, AY], color=rule_color, lw=1.5, zorder=1)

        # Tick marks and labels
        if list_of_axis_tick_values is None:
            list_of_axis_tick_values = []
            last_tick_x = -1.0
            if break_years[-1] - break_years[0] >= 3:
                # Yearly candidates for multi-year timelines
                candidates = list(range(int(np.ceil(break_years[0])), int(np.floor(break_years[-1])) + 1))
                minimum_tick_spacing = 0.035
            else:
                # Monthly candidates for short timelines
                candidates = list(pd.date_range(
                    pd.Timestamp(year=int(np.floor(break_years[0])), month=1, day=1),
                    pd.Timestamp(year=int(np.floor(break_years[-1])) + 1, month=1, day=1),
                    freq="MS"))
                candidates = [c for c in candidates if break_years[0] <= _to_year(c) <= break_years[-1]]
                minimum_tick_spacing = 0.05
            for candidate in candidates:
                if X(candidate) - last_tick_x >= minimum_tick_spacing:
                    list_of_axis_tick_values.append(candidate)
                    last_tick_x = X(candidate)
        for tick_index, tick in enumerate(list_of_axis_tick_values):
            if isinstance(tick, (int, float, np.integer, np.floating)):
                tick_year = float(tick)
                tick_label = str(int(tick_year)) if tick_year.is_integer() else str(tick)
            else:
                tick_timestamp = pd.Timestamp(tick)
                show_year = tick_index == 0 or tick_timestamp.month == 1
                tick_label = tick_timestamp.strftime("%b %Y" if show_year else "%b")
            ax.plot([X(tick)] * 2, [AY - 0.006, AY + 0.006], color=rule_color, lw=1)
            ax.text(X(tick), AY - 0.018, tick_label, fontsize=9.5, color=light_text_color, ha="center", va="top")

        # Note about axis compression, centered on the first segment
        if axis_note is not None:
            note_x = (X(break_years[0]) + X(break_years[1])) / 2
            ax.text(note_x, AY + 0.012, axis_note, fontsize=9, color=light_text_color, ha="center", style="italic")

        # Draw each event
        tier_heights = {i + 1: h for i, h in enumerate(list_of_tier_heights)}
        for i, row in events.iterrows():
            tier = tiers[i]
            if tier == 0 or abs(tier) not in tier_heights:
                raise ValueError("Tier values must be non-zero and within +/-" + str(len(tier_heights)) + ".")
            color = _color_for(row)
            strong = bool(row[emphasis_column_name]) if emphasis_column_name is not None else False
            is_span = not pd.isna(row["_end_year"])
            x = X(row["_year"])
            up = tier > 0
            h = tier_heights[abs(tier)]

            # Text alignment
            if alignment_column_name is not None and isinstance(row[alignment_column_name], str):
                ha = row[alignment_column_name].lower()
            else:
                ha = "right" if x > 0.88 else "left"
            dx = 0.004 if ha == "left" else -0.004

            if is_span:
                # Shaded band over the date range, with the text block just beyond it
                band_y = AY + h if up else AY - h - 0.005
                ax.plot([x, X(row["_end_year"])], [band_y, band_y], color=color, lw=5,
                        alpha=0.35, solid_capstyle="butt")
                text_y = band_y + 0.012 if up else band_y - 0.012
                dx = 0
            else:
                # Stem and dot
                stem_start = AY if up else AY - 0.032
                stem_end = AY + h if up else AY - h - 0.03
                ax.plot([x, x], [stem_start, stem_end], color=color if strong else rule_color, lw=1.2, zorder=1)
                ax.scatter([x], [AY], s=70 if strong else 40, color=color, zorder=3,
                           edgecolor="white", linewidth=1.5)
                text_y = AY + h if up else AY - h - 0.035

            # Stack the date label, headline, and description
            lines = [(_date_label_for(row), date_font_size, "bold", color),
                     (str(row[label_column_name]), label_font_size, "semibold", text_color)]
            if description_column_name is not None:
                description = _wrap(row[description_column_name], event_text_wrap_width)
                if description:
                    lines.append((description, description_font_size, "normal", muted_text_color))
            if up:
                lines = lines[::-1]
            y = text_y
            for text, size, weight, text_line_color in lines:
                t = ax.text(x + dx, y, text, fontsize=size, weight=weight, color=text_line_color,
                            ha=ha, va="bottom" if up else "top", linespacing=1.3)
                step = _height_of(t) + 0.006
                y = y + step if up else y - step

        # Footer: theme panels on the left, headline statistics on the right
        if has_footer:
            ax.plot([axis_left, axis_right], [0.2, 0.2], color=rule_color, lw=1)
            panels_right = 0.69 if list_of_footer_stats else axis_right
            if list_of_footer_panels:
                panel_width = (panels_right - axis_left) / len(list_of_footer_panels)
                for j, panel in enumerate(list_of_footer_panels):
                    panel_x = axis_left + j * panel_width
                    ax.text(panel_x, 0.175, panel.get("title", ""), fontsize=12.5, weight="semibold",
                            color=text_color, va="top")
                    ax.text(panel_x, 0.145, _wrap(panel.get("text", ""), footer_text_wrap_width),
                            fontsize=10.5, color=muted_text_color, va="top", linespacing=1.4)
            if list_of_footer_stats:
                if footer_stats_color is None:
                    footer_stats_color = next(iter(dict_of_category_colors.values()), text_color)
                stats_left = 0.71 if list_of_footer_panels else axis_left
                if footer_stats_title is not None:
                    ax.text(stats_left, 0.175, footer_stats_title, fontsize=12.5, weight="semibold",
                            color=text_color, va="top")
                stat_width = (axis_right - stats_left) / max(len(list_of_footer_stats), 1)
                stat_width = min(stat_width, 0.087) if list_of_footer_panels else stat_width
                for j, (value, label) in enumerate(list_of_footer_stats):
                    stat_x = stats_left + j * stat_width
                    ax.text(stat_x, 0.145, str(value), fontsize=30, weight="bold",
                            color=footer_stats_color, va="top")
                    ax.text(stat_x, 0.098, str(label), fontsize=10, color=muted_text_color,
                            va="top", linespacing=1.3)

        # Sources and caption at the bottom
        bottom_text = ""
        if data_source_for_plot is not None:
            bottom_text = "Sources: " + data_source_for_plot
        if caption_for_plot is not None:
            bottom_text = (bottom_text + " " if bottom_text else "") + caption_for_plot
        if bottom_text:
            ax.text(axis_left, 0.025, textwrap.fill(bottom_text, 230, break_long_words=False),
                    fontsize=9, color=light_text_color, va="bottom")

        # If filepath_to_save_plot is provided, save the plot
        if filepath_to_save_plot is not None:
            fig.savefig(filepath_to_save_plot, dpi=dpi, facecolor="white")

        # Show plot
        plt.show()

        # Clear plot
        plt.clf()
