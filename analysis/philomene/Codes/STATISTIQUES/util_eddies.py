import math
from os import path
import sys
import os
import warnings
warnings.filterwarnings(
    "ignore",
    message=r"Possible issue encountered when converting Shape #\d+ to GeoJSON: Shapefile format requires that polygons contain at least one exterior ring.*"
)
import shapefile
import fiona
import numpy as np


class SHPC_class:
    """We are assuming that eddies are indexed from 1, without jump, for
    each date.

    """

    def __init__(self, SHPC_dir, with_fiona=False):
        if not os.access(SHPC_dir, os.R_OK):
            print(f"{SHPC_dir} not readable", file=sys.stderr)
            raise OSError

        self.dir = SHPC_dir
        self.with_fiona = with_fiona

        # Define self.n_slices
        # {{{

        fname = path.join(SHPC_dir, "n_slices.txt")

        try:
            with open(fname) as f:
                self.n_slices = int(f.read())
        except FileNotFoundError:
            print(fname, "not found. Creating it...")
            self.n_slices = 0

            while True:
                slice_dir = path.join(SHPC_dir, f"Slice_{self.n_slices}")

                if not path.isdir(slice_dir):
                    break

                self.n_slices += 1

            if self.n_slices == 0:
                print("util_eddies:SHPC_class:init:No slice found")
                sys.exit(1)
            else:
                with open(fname, "w", encoding="utf-8") as f:
                    f.write(f"{self.n_slices}\n")

        # }}}

        self._readers = [
            {"Anticyclones": {}, "Cyclones": {}} for i in range(self.n_slices)
        ]

        # Define self.d_init. self.d_init is a list containing
        # one element for each slice.
        # {{{

        self.d_init = []
        d_stop = []

        for i_slice in range(self.n_slices):
            fname = path.join(SHPC_dir, f"Slice_{i_slice}", "date_range.txt")

            with open(fname) as f_obj:
                d_init_slice, d_stop_slice = f_obj.readline()[:-1].split()

            d_init_slice = int(d_init_slice)
            d_stop_slice = int(d_stop_slice)
            assert d_stop_slice >= d_init_slice
            self.d_init.append(d_init_slice)
            d_stop.append(d_stop_slice)

        assert self.d_init[1:] == d_stop[:-1]

        # }}}

        self._ishape_last = [
            {"Anticyclones": None, "Cyclones": None}
            for i in range(self.n_slices)
        ]

        # Number of eddies at each date:
        self._e_max = [
            {"Anticyclones": None, "Cyclones": None}
            for i in range(self.n_slices)
        ]

        # We only need d_stop for the last slice in order to define
        # n_dates. self.n_dates is a numpy array, one element for each
        # slice.
        self.n_dates = np.ediff1d(
            self.d_init, to_end=d_stop[-1] - self.d_init[-1]
        )

        # self._i_slice is a list containing one element for each date
        # of each slice:

        self._i_slice = []

        for i_slice, n_dates in enumerate(self.n_dates):
            if n_dates == 0:
                print(
                    f"Warning: no date in slice {i_slice} according to "
                    "date_range.txt"
                )

            self._i_slice.extend(n_dates * [i_slice])

        self._n_shapes = [
            {"Anticyclones": 0, "Cyclones": 0} for i in range(self.n_slices)
        ]

    def get_ishape_last(self, i_slice, orientation):
        """Defines and returns self._ishape_last[i_slice][orientation], which
        is a numpy array. Can return None if ishape_last.txt does not
        exist and cannot be created. Also defines
        self._e_max[i_slice][orientation].

        """

        if self._ishape_last[i_slice][orientation] is None:
            fname = path.join(
                self.dir, f"Slice_{i_slice}", orientation, "ishape_last.txt"
            )

            try:
                self._ishape_last[i_slice][orientation] = np.loadtxt(
                    fname, dtype=int, ndmin=1
                )
            except OSError:
                print("Could not read", fname)
                print("Creating it...")
                self._ishape_last[i_slice][orientation] = (
                    self._create_ishape_last(i_slice, orientation)
                )

            if self._ishape_last[i_slice][orientation] is not None:
                assert self._ishape_last[i_slice][orientation].size != 0

                if i_slice != self.n_slices - 1:
                    assert (
                        self._ishape_last[i_slice][orientation].size
                        == self.n_dates[i_slice]
                    )

                self._e_max[i_slice][orientation] = np.ediff1d(
                    self._ishape_last[i_slice][orientation],
                    to_begin=self._ishape_last[i_slice][orientation][0] + 1,
                )

        return self._ishape_last[i_slice][orientation]

    def get_reader(self, i_slice, orientation, layer):
        if layer not in self._readers[i_slice][orientation]:
            my_shapefile = path.join(
                self.dir, f"Slice_{i_slice}", orientation, layer + ".shp"
            )

            try:
                if self.with_fiona:
                    self._readers[i_slice][orientation][layer] = fiona.open(
                        my_shapefile
                    )
                else:
                    self._readers[i_slice][orientation][layer] = (
                        shapefile.Reader(my_shapefile)
                    )
            except (shapefile.ShapefileException, fiona.errors.DriverError):
                print(f"get_reader: {my_shapefile} not found", file=sys.stderr)
                self._readers[i_slice][orientation][layer] = None

        return self._readers[i_slice][orientation][layer]

    def get_n_shapes(self, i_slice, orientation):
        if self._n_shapes[i_slice][orientation] == 0:
            reader = self.get_reader(i_slice, orientation, layer="extremum")
            self._n_shapes[i_slice][orientation] = len(reader)

        return self._n_shapes[i_slice][orientation]

    def _create_ishape_last(self, i_slice, orientation):
        """Creates the file ishape_last.txt and returns the
        corresponding numpy array. Returns None if it cannot get a
        reader.

        """

        last_date = self.d_init[i_slice]
        date_ishape = []  # list of tuples (date, ishape)
        reader = self.get_reader(i_slice, orientation, "extremum")

        if reader is None:
            print('Could not create "ishape_last.txt".')
            ishape_last = None
        else:
            if len(reader) == 0:
                ishape_last = np.full(self.n_dates[i_slice], -1)
            else:
                if self.with_fiona:
                    for ishape, rec in enumerate(reader):
                        if rec["properties"]["date"] != last_date:
                            date_ishape.append((last_date, ishape - 1))
                            last_date = rec["properties"]["date"]
                else:
                    for ishape, rec in enumerate(
                        reader.iterRecords(fields=["date"])
                    ):
                        if rec.date != last_date:
                            date_ishape.append((last_date, ishape - 1))
                            last_date = rec.date

                date_ishape.append((last_date, ishape))
                date_ishape = np.array(date_ishape)

                # Replace date by repetition of date factor:
                date_ishape[:-1, 0] = np.ediff1d(date_ishape[:, 0])
                date_ishape[-1, 0] = (
                    self.d_init[i_slice] + self.n_dates[i_slice] - last_date
                )

                ishape_last = []

                for repet_factor, ishape in date_ishape:
                    ishape_last.extend(repet_factor * [ishape])

                ishape_last = np.array(ishape_last)
                fname = path.join(
                    self.dir,
                    f"Slice_{i_slice}",
                    orientation,
                    "ishape_last.txt",
                )
                np.savetxt(fname, ishape_last, fmt="%.0d")

        return ishape_last

    def get_slice(self, date_index):
        """Return the slice such that date_index is in the date range
        of the slice."""

        if date_index < self.d_init[0]:
            i_slice = None
        else:
            try:
                i_slice = self._i_slice[date_index - self.d_init[0]]
            except IndexError:
                # This can happen in particular if date_index=d_init[0]
                # and all the slices have empty date ranges.
                i_slice = None

        return i_slice

    def comp_ishape(self, date, intra_i, orientation):
        """Compute the location in the shapefiles, given the date index and
        the intra-date eddy index: return `(i_slice, ishape)`.

        Returns None for ishape if i_slice is None or ishape_last is
        None or intra_i is greater than the maximum value.

        """

        i_slice = self.get_slice(date)

        if i_slice is None:
            ishape = None
        else:
            ishape_last = self.get_ishape_last(i_slice, orientation)

            if ishape_last is None:
                ishape = None
            else:
                k = date - self.d_init[i_slice]
                assert k >= 0
                assert 1 <= intra_i

                if intra_i <= self._e_max[i_slice][orientation][k]:
                    if k == 0:
                        ishape = intra_i - 1
                    else:
                        # k >= 1
                        ishape = ishape_last[k - 1] + intra_i
                else:
                    ishape = None

        return i_slice, ishape

    def comp_ishape_n(self, inter_i, e_overestim, orientation):
        """Compute the location in the shapefiles, given the inter-date eddy
        index: return `(i_slice, ishape)`.

        Returns None if ishape_last is None or intra_i is greater
        than the maximum value.

        """

        date, intra_i = node_to_date_eddy(inter_i, e_overestim)
        return self.comp_ishape(date, intra_i, orientation)

    def comp_ishape_n_date_range(self, inter_i, e_overestim, orientation, date_range):
        """Compute the location in the shapefiles, given the inter-date eddy
        index: return `(i_slice, ishape)`.

        Returns None if ishape_last is None or intra_i is greater
        than the maximum value.

        """
        date, intra_i = node_to_date_eddy(inter_i, e_overestim)
        # print('date range and date:', date_range, date)
 
        if date>=date_range[0] and date<=date_range[1]:
            # print('ok')
            return self.comp_ishape(date, intra_i, orientation)
        else:
            return None, None

    def comp_ishape_n_set_days(self, inter_i, e_overestim, orientation, set_days):
        """Compute the location in the shapefiles, given the inter-date eddy
        index: return `(i_slice, ishape)`.

        Returns None if ishape_last is None or intra_i is greater
        than the maximum value.

        """
        date, intra_i = node_to_date_eddy(inter_i, e_overestim)
 
        if date in set_days:
            return self.comp_ishape(date, intra_i, orientation)
        else:
            return None, None




    def ishape_range(self, date, orientation):
        """Returns an empty list if ishape_last was not found and could not be
        created.

        """

        i_slice, ishape_start = self.comp_ishape(date, 1, orientation)

        if ishape_start is None:
            return i_slice, []
        else:
            ishape_stop = (
                self._ishape_last[i_slice][orientation][
                    date - self.d_init[i_slice]
                ]
                + 1
            )
            return i_slice, range(ishape_start, ishape_stop)


def in_window(point, window, modulate=True):
    llcrnrlon, llcrnrlat, urcrnrlon, urcrnrlat = window

    if modulate:
        urcrnrlon += math.ceil((llcrnrlon - urcrnrlon) / 360) * 360
        # (in [llcrnrlon, llcrnrlon + 360[)

    longit = point[0] + math.ceil((llcrnrlon - point[0]) / 360) * 360
    # (in [llcrnrlon, llcrnrlon + 360[)

    return longit <= urcrnrlon and llcrnrlat <= point[1] <= urcrnrlat


def other_orient(orientation):
    if orientation == "Cyclones":
        return "Anticyclones"
    else:
        return "Cyclones"


def node_to_date_eddy(inter_i, e_overestim, only_date=False):
    """Convert from inter-date eddy index to date index and intra-date
    eddy index.

    """
    k = (inter_i - 1) // e_overestim

    if only_date:
        return k
    else:
        return k, inter_i - k * e_overestim


def date_eddy_to_node(date, intra_i, e_overestim):
    """Convert from eddy identification in shapefiles to node
    identification in graph.

    """
    return date * e_overestim + intra_i

def select_ishapes(
    d, SHPC: SHPC_class, orientation: str, window: list = None
):
    """Select ishapes at date d and in window."""

    i_slice, ishape_list = SHPC.ishape_range(d, orientation)

    if i_slice is None:
        ishape_list_filt = []
    elif window is None:
        ishape_list_filt = ishape_list
    else:
        ishape_list_filt = []
        reader = SHPC.get_reader(i_slice, orientation, layer="extremum")

        for ishape in ishape_list:
            points = reader.shape(ishape).points[0]
            if in_window(points, window):
                ishape_list_filt.append(ishape)

    return i_slice, ishape_list_filt