import os
import tempfile
import unittest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from analysistoolbox.visualizations import PlotEventTimeline

class TestPlotEventTimeline(unittest.TestCase):

    def setUp(self):
        # Create a sample dataframe of events with datetime dates
        self.dataframe = pd.DataFrame({
            'Date': pd.to_datetime(['2025-01-15', '2025-03-01', '2025-03-20', '2025-05-20',
                                    '2025-08-01', '2025-09-15', '2025-11-10']),
            'Milestone': ['Kickoff', 'Design sign-off', 'Vendor selected', 'Beta release',
                          'Security audit', 'Pricing set', 'General availability'],
            'Detail': ['Team staffed and charter approved', 'Final UX approved', 'Three bids reviewed',
                       '500 pilot users', 'Two findings, both fixed', 'Two tiers', 'Launched in three regions'],
            'Type': ['Planning', 'Planning', 'Planning', 'Release', 'Risk', 'Planning', 'Release'],
            'End': [None, None, None, pd.Timestamp('2025-07-15'), None, None, None],
        })
        self.colors = {'Release': '#1f4e8c', 'Risk': '#c2410c'}
        self.temp_dir = tempfile.mkdtemp()

    def test_basic_plot(self):
        # Test basic timeline with automatic tiers and ticks
        PlotEventTimeline(self.dataframe, 'Date', 'Milestone')

    def test_plot_with_categories_and_descriptions(self):
        # Test timeline with category colors, descriptions, and a span event
        PlotEventTimeline(
            self.dataframe, 'Date', 'Milestone',
            description_column_name='Detail',
            category_column_name='Type',
            end_date_column_name='End',
            dict_of_category_colors=self.colors,
            title_for_plot='Platform launch, 2025',
            subtitle_for_plot='Milestones from kickoff to general availability',
            data_source_for_plot='Project tracker',
            figure_size=(14, 8)
        )

    def test_plot_with_numeric_years_and_compression(self):
        # Test numeric year dates with a compressed axis and a footer
        events = pd.DataFrame({
            'Year': [1996, 2008, 2012, 2020, 2024.5, 2026.4],
            'Headline': ['Start', 'Launch', 'Bonuses', 'Review', 'Lawsuit', 'Ruling'],
            'Category': ['Other', 'Other', 'Payment', 'Other', 'Litigation', 'Litigation'],
            'Tier': [2, -2, 3, -1, 1, -3],
            'Emphasize': [False, False, True, False, True, True],
        })
        PlotEventTimeline(
            events, 'Year', 'Headline',
            category_column_name='Category',
            tier_column_name='Tier',
            emphasis_column_name='Emphasize',
            dict_of_category_colors={'Payment': '#1f4e8c', 'Litigation': '#c2410c'},
            list_of_axis_breakpoints=[(1996, 0), (2011, 0.2), (2020, 0.5), (2027.9, 1)],
            axis_note='scale compressed before 2011',
            list_of_footer_panels=[{'title': 'Theme one', 'text': 'A short explanation of the first theme.'},
                                   {'title': 'Theme two', 'text': 'A short explanation of the second theme.'}],
            footer_stats_title='Baseline',
            list_of_footer_stats=[('3.99', 'average'), ('15', 'five-star')]
        )

    def test_save_plot(self):
        # Test saving the plot to a file
        filepath = os.path.join(self.temp_dir, 'timeline.png')
        PlotEventTimeline(self.dataframe, 'Date', 'Milestone', filepath_to_save_plot=filepath)
        self.assertTrue(os.path.exists(filepath))

    def test_invalid_inputs(self):
        # Test that a missing column raises an error
        with self.assertRaises(ValueError):
            PlotEventTimeline(self.dataframe, 'Date', 'Not a column')
        # Test that a bad file extension raises an error
        with self.assertRaises(ValueError):
            PlotEventTimeline(self.dataframe, 'Date', 'Milestone', filepath_to_save_plot='timeline.pdf')
        # Test that an out-of-range tier raises an error
        bad_tiers = self.dataframe.assign(Tier=[1, -1, 5, 2, -2, 3, -3])
        with self.assertRaises(ValueError):
            PlotEventTimeline(bad_tiers, 'Date', 'Milestone', tier_column_name='Tier')

    def tearDown(self):
        # Clear the plot
        plt.clf()
        plt.close('all')

if __name__ == '__main__':
    unittest.main()
