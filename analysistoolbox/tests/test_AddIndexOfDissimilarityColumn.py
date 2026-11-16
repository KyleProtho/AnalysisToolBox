import unittest

import numpy as np
import pandas as pd

from analysistoolbox.data_processing import AddIndexOfDissimilarityColumn


class TestAddIndexOfDissimilarityColumn(unittest.TestCase):

    def setUp(self):
        # Four tracts in one city; group totals are 2000 each, so D = 0.5 * (0.4 + 0.3 + 0.4 + 0.3) = 0.7
        self.tracts_df = pd.DataFrame({
            'Tract': ['001', '002', '003', '004'],
            'Group A': [900, 800, 100, 200],
            'Group B': [100, 200, 900, 800],
        })

    def test_known_index_value(self):
        result = AddIndexOfDissimilarityColumn(self.tracts_df, 'Group A', 'Group B')
        self.assertTrue(np.allclose(result['Index of Dissimilarity'], 0.7))

    def test_contributions_sum_to_index(self):
        result = AddIndexOfDissimilarityColumn(self.tracts_df, 'Group A', 'Group B')
        self.assertAlmostEqual(result['Dissimilarity Contribution'].sum(), 0.7)

    def test_original_dataframe_is_not_modified(self):
        AddIndexOfDissimilarityColumn(self.tracts_df, 'Group A', 'Group B')
        self.assertNotIn('Index of Dissimilarity', self.tracts_df.columns)

    def test_perfect_evenness_and_complete_segregation(self):
        even_df = pd.DataFrame({'Group A': [10, 20, 30], 'Group B': [100, 200, 300]})
        segregated_df = pd.DataFrame({'Group A': [10, 0, 30], 'Group B': [0, 50, 0]})
        even_result = AddIndexOfDissimilarityColumn(even_df, 'Group A', 'Group B')
        segregated_result = AddIndexOfDissimilarityColumn(segregated_df, 'Group A', 'Group B')
        self.assertTrue(np.allclose(even_result['Index of Dissimilarity'], 0.0))
        self.assertTrue(np.allclose(segregated_result['Index of Dissimilarity'], 1.0))

    def test_index_calculated_within_groups(self):
        counties_df = pd.concat([
            self.tracts_df.assign(County='Adams'),
            pd.DataFrame({
                'Tract': ['101', '102'],
                'Group A': [50, 100],
                'Group B': [50, 100],
                'County': ['Baker', 'Baker'],
            }),
        ], ignore_index=True)
        result = AddIndexOfDissimilarityColumn(
            counties_df, 'Group A', 'Group B', list_of_grouping_variables=['County']
        )
        adams = result[result['County'] == 'Adams']
        baker = result[result['County'] == 'Baker']
        self.assertTrue(np.allclose(adams['Index of Dissimilarity'], 0.7))
        self.assertTrue(np.allclose(baker['Index of Dissimilarity'], 0.0))

    def test_group_with_zero_total_is_missing(self):
        df = pd.DataFrame({
            'County': ['Adams', 'Adams', 'Baker', 'Baker'],
            'Group A': [10, 20, 5, 5],
            'Group B': [0, 0, 5, 10],
        })
        result = AddIndexOfDissimilarityColumn(
            df, 'Group A', 'Group B', list_of_grouping_variables=['County']
        )
        self.assertTrue(result.loc[result['County'] == 'Adams', 'Index of Dissimilarity'].isna().all())
        self.assertTrue(result.loc[result['County'] == 'Baker', 'Index of Dissimilarity'].notna().all())

    def test_missing_counts_are_excluded(self):
        df = self.tracts_df.copy()
        df['Group A'] = df['Group A'].astype(float)
        df.loc[4] = ['005', np.nan, 500.0]
        result = AddIndexOfDissimilarityColumn(df, 'Group A', 'Group B')
        self.assertTrue(np.allclose(result['Index of Dissimilarity'], 0.7))
        self.assertTrue(np.isnan(result.loc[4, 'Dissimilarity Contribution']))

    def test_custom_column_names_and_no_contribution(self):
        result = AddIndexOfDissimilarityColumn(
            self.tracts_df, 'Group A', 'Group B',
            index_column_name='D', add_contribution_column=False
        )
        self.assertIn('D', result.columns)
        self.assertNotIn('Dissimilarity Contribution', result.columns)

    def test_negative_counts_raise(self):
        df = self.tracts_df.copy()
        df.loc[0, 'Group A'] = -1
        with self.assertRaises(ValueError):
            AddIndexOfDissimilarityColumn(df, 'Group A', 'Group B')

    def test_missing_column_raises(self):
        with self.assertRaises(ValueError):
            AddIndexOfDissimilarityColumn(self.tracts_df, 'Group A', 'Group C')


if __name__ == '__main__':
    unittest.main()
