import numpy as np
import time
import scipy.linalg
from tqdm import tqdm
from scipy.linalg import toeplitz, companion
from scipy.optimize import least_squares, leastsq

import warnings

# The stability chart uses Qt when available and falls back to Tk;
# Model.select_poles() reports when neither can be used.
try:
    import tkinter as tk
except ImportError:
    tk = None

import pyuff


def _freq_to_index(freq, target, label):
    """Return the index of ``freq`` closest to ``target``.

    Warns when ``target`` falls outside the range spanned by ``freq``, since
    ``np.argmin`` would otherwise silently clamp to the first or last bin.
    """
    target = float(target)
    if len(freq) == 0:
        raise ValueError('frequency vector is empty')
    if target < freq[0] or target > freq[-1]:
        warnings.warn(
            f'{label} ({target}) is outside the frequency range '
            f'[{freq[0]}, {freq[-1]}]; clamping to the nearest bin.',
            stacklevel=2,
        )
    return int(np.argmin(np.abs(freq - target)))

from .pole_picking import SelectPoles
from ._deprecation import DeprecatedAttribute, reject_both
from . import tools
from . import stabilization
from . import normal_modes

class Model():
    """
    Modal model of frequency response functions.
    """

    # Deprecated attribute names (SEP 2), kept through v1.x.
    lower = DeprecatedAttribute('freq_lower')
    upper = DeprecatedAttribute('freq_upper')
    pole_xi = DeprecatedAttribute('pole_damping_ratio')
    pole_ind = DeprecatedAttribute('pole_idx')
    nat_freq = DeprecatedAttribute('natural_freq')
    nat_xi = DeprecatedAttribute('damping_ratio')
    H = DeprecatedAttribute('frf_reconstructed')

    def __init__(self,
                 frf=None,
                 freq=None,
                 dt=None,
                 freq_lower=50,
                 freq_upper=10000,
                 pol_order_high=100,
                 pyfrf=False,
                 get_partfactors=False,
                 driving_point=None,
                 frf_form='accelerance',
                 *,
                 frf_type=None,
                 lower=None,
                 upper=None):
        """
        :param frf: Frequency response function matrix
            A ndarray with shape `(n_locations, n_frequency_points)`.
        :type frf: ndarray
        :param freq: Frequency array
        :type freq: array
        :param freq_lower: Lower limit for pole determination [Hz]
        :type freq_lower: int, float
        :param freq_upper: Upper limit for pole determination [Hz]
        :type freq_upper: int, float
        :param pol_order_high: Highest order of the polynomial
        :type pol_order_high: int
        :param pyfrf: add FRFs directly from the pyFRF object
        :type pyfrf: bool
        :param get_partfactors: calculate the participation factors.
        :type get_partfactors: bool
        :param driving point: the index of the driving point (used to scale
            the modal constants to modal shapes)
        :type driving_point: int, defaults to None
        :param frf_form: type of the Frequency Response Function. Must be 'receptance',
            'mobility' or 'accelerance'. The correct FRF type selection is important for
            the LSFD algorithm.
        :param frf_type: deprecated; use ``frf_form`` instead.
        :param lower: deprecated; use ``freq_lower`` instead.
        :param upper: deprecated; use ``freq_upper`` instead.
        """
        if frf_type is not None:
            warnings.warn(
                "frf_type is deprecated; use frf_form instead",
                DeprecationWarning,
                stacklevel=2,
            )
            frf_form = frf_type
        if lower is not None:
            warnings.warn(
                "lower is deprecated; use freq_lower instead",
                DeprecationWarning,
                stacklevel=2,
            )
            reject_both('lower', 'freq_lower', freq_lower, 50)
            freq_lower = lower
        if upper is not None:
            warnings.warn(
                "upper is deprecated; use freq_upper instead",
                DeprecationWarning,
                stacklevel=2,
            )
            reject_both('upper', 'freq_upper', freq_upper, 10000)
            freq_upper = upper
        try:
            self.freq_lower = float(freq_lower)
        except:
            raise Exception('freq_lower must be float or integer')
        if self.freq_lower < 0:
            raise Exception('freq_lower must be more than or equal to zero')

        try:
            self.freq_upper = float(freq_upper)
        except:
            raise Exception('freq_upper must be float or integer')
        if self.freq_upper < self.freq_lower:
            raise Exception('freq_upper must be greater than freq_lower')

        if pyfrf:
            self.frf = 0
        elif not pyfrf and frf is not None and freq is not None:
            try:
                self.frf = np.asarray(frf)
            except:
                raise Exception('cannot convert frf to numpy ndarray')
            if self.frf.ndim == 1:
                self.frf = np.array([self.frf])

            try:
                self.freq = np.asarray(freq)
            except:
                raise Exception('cannot convert freq to a numpy array')
            if self.freq.ndim != 1:
                raise Exception(f'ndim of freq is not equal to 1 ({self.freq.ndim})')

            # Cut off the frequencies above 'freq_upper' argument
            cutoff_ind = _freq_to_index(self.freq, self.freq_upper, 'freq_upper')
            self.frf = self.frf[:, :cutoff_ind]
            self.freq = self.freq[:cutoff_ind]
        else:
            # The FRFs will be added from UFF
            pass

        if not isinstance(pol_order_high, int):
            raise Exception('pol_order_high must be an integer')
        self.pol_order_high = pol_order_high

        if self.pol_order_high <= 0:
            raise Exception('pol_order_high must be more than zero')

        if not pyfrf and frf is not None and freq is not None:
            self.omega = 2 * np.pi * self.freq
            if dt is None:
                self.sampling_time = 1/(2*self.freq[-1])
            else:
                self.sampling_time = dt

        if not isinstance(driving_point, int) and driving_point is not None:
            raise Exception('"driving_point" must be an integer')
        self.driving_point = driving_point
        self._validate_driving_point()

        if frf_form not in ['receptance', 'mobility', 'accelerance']:
            raise Exception('"frf_form" must be "receptance", "mobility" or "accelerance".')
        else:
            self.frf_form = frf_form
       
        self.get_participation_factors = get_partfactors

    def _validate_driving_point(self):
        """Validate ``self.driving_point`` against the current FRF matrix.

        Skipped when FRFs are not yet populated (``add_frf`` / ``read_uff``
        flow) or when no driving point was requested.
        """
        if self.driving_point is None:
            return
        if not hasattr(self, 'frf') or isinstance(self.frf, int):
            return
        if self.driving_point >= self.frf.shape[0]:
            raise IndexError(
                f'"driving_point" ({self.driving_point}) must be a valid '
                f'index of the FRF matrix (n_locations = {self.frf.shape[0]}).'
            )

    def add_frf(self, pyfrf_object):
        """
        Add an FRF at the next location.

        This method can be used in relation to pyFRF from Open Modal (https://github.com/openmodal)

        :param pyfrf_object: FRF object from pyFRF
        :type pyfrf_object: object
        """
        freq = np.asarray(pyfrf_object.get_f_axis())

        if not isinstance(self.frf, int):
            if not hasattr(self, 'freq') or self.freq.shape != freq.shape \
                    or not np.allclose(self.freq, freq):
                raise ValueError(
                    'frequency axis of the new pyFRF object does not match '
                    'the existing one; cannot stack FRFs onto a different '
                    'frequency grid.'
                )

        self.freq = freq
        self.omega = 2 * np.pi * self.freq
        self.sampling_time = 1/(2*self.freq[-1])

        new_frf = np.vstack(pyfrf_object.get_FRF('default', 'receptance'))

        if isinstance(self.frf, int):
            self.frf = new_frf.T
        else:
            self.frf = np.concatenate((self.frf, new_frf.T), axis=0)
        self._validate_driving_point()

    def read_uff(self, uff_filename):
        """
        Add FRFs from a UFF file.

        :param uff_filename: The file to read.
        :type uff_filename: str
        """
        try:
            uff_file = pyuff.UFF(uff_filename)
        except:
            raise Exception('cannot open uff file')
        
        set_types = uff_file.get_set_types()
        if 58 not in set_types:
            raise Exception('no FRFs in uff file')
        
        ind58 = np.argwhere(set_types==58)[:, 0]
        
        uff_data = uff_file.read_sets()
        uffFRF = np.asarray([uff_data[ind]['data'] for ind in ind58 if uff_data[ind]['func_type'] == 4])
        ufffreq = np.asarray([uff_data[ind]['x'] for ind in ind58 if uff_data[ind]['func_type'] == 4])[0]

        cutoff_ind = _freq_to_index(ufffreq, self.freq_upper, 'freq_upper')

        self.freq = ufffreq[:cutoff_ind]
        self.omega = 2 * np.pi * self.freq
        self.sampling_time = 1/(2*self.freq[-1])

        self.frf = uffFRF[:, :cutoff_ind]
        self._validate_driving_point()

        if uff_data[ind58[0]]['ordinate_spec_data_type'] == 8:
            self.frf_form = 'receptance'
        elif uff_data[ind58[0]]['ordinate_spec_data_type'] == 11:
            self.frf_form = 'mobility'
        elif uff_data[ind58[0]]['ordinate_spec_data_type'] == 12:
            self.frf_form = 'accelerance'
        else:
            print('Warning: frf_form cannot be obtained from the uff file. Assuming "receptance".')
            self.frf_form = 'receptance'

    def get_poles(self, method='lscf', show_progress=True):
        """Compute poles based on polynomial approximation of FRF.

        :param method: The method of poles calculation ("lscf", "lsce", "rfp" or "rfp segment").
        :param show_progress: Show progress bar

        LSCF
        ====

        Source: https://github.com/openmodal/OpenModal/blob/master/OpenModal/analysis/lscf.py

        The LSCF method is an frequency-domain Linear Least Squares
        estimator optimized for modal parameter estimation. The choice of
        the most important algorithm characteristics is based on the
        results in [1] (Section 5.3.3.) and can be summarized as:

            - Formulation: the normal equations [1]
              (Eq. 5.26: [sum(Tk - Sk.H * Rk^-1 * Sk)]*ThetaA=D*ThetaA = 0)
              are constructed for the common denominator discrete-time
              model in the Z-domain. Consequently, by looping over the
              outputs and inputs, the submatrices Rk, Sk, and Tk are
              formulated through the use of the FFT algorithm as Toeplitz
              structured (n+1) square matrices. Using complex coefficients,
              the FRF data within the frequency band of interest (FRF-zoom)
              is projected in the Z-domain in the interval of [0, 2*pi] in
              order to improve numerical conditioning. (In the case that
              real coefficients are used, the data is projected in the
              interval of [0, pi].) The projecting on an interval that does
              not completely describe the unity circle, say [0, alpha*2*pi]
              where alpha is typically 0.9-0.95. Deliberately over-modeling
              is best applied to cope with discontinuities. This is
              justified by the use of a discrete time model in the Z-domain,
              which is much more robust for a high order of the transfer
              function polynomials.

            - Solver: the normal equations can be solved for the
              denominator coefficients ThetaA by computing the Least-Squares
              (LS) or mixed Total-Least-Squares (TLS) solution. The inverse
              of the square matrix D for the LS solution is computed by
              means of a pseudo inverse operation for reasons of numerical
              stability, while the mixed LS-TLS solution is computed using
              an SVD (Singular Value Decomposition).

        Literature:
            [1] Verboven, P., Frequency-domain System Identification for
                Modal Analysis, Ph. D. thesis, Mechanical Engineering Dept.
                (WERK), Vrije Universiteit Brussel, Brussel, (Belgium),
                May 2002, (http://mech.vub.ac.be/avrg/PhD/thesis_PV_web.pdf)
            [2] Verboven, P., Guillaume, P., Cauberghe, B., Parloo, E. and
                Vanlanduit S., Stabilization Charts and Uncertainty Bounds
                For Frequency-Domain Linear Least Squares Estimators, Vrije
                Universiteit Brussel(VUB), Mechanical Engineering Dept.
                (WERK), Acoustic and Vibration Research Group (AVRG),
                Pleinlaan 2, B-1050 Brussels, Belgium,
                e-mail: Peter.Verboven@vub.ac.be, url:
                (http://sem-proceedings.com/21i/sem.org-IMAC-XXI-Conf-s02p01
                -Stabilization-Charts-Uncertainty-Bounds-Frequency-Domain-
                Linear-Least.pdf)
            [3] P. Guillaume, P. Verboven, S. Vanlanduit, H. Van der
                Auweraer, B. Peeters, A Poly-Reference Implementation of the
                Least-Squares Complex Frequency-Domain Estimator, Vrije
                Universiteit Brussel, LMS International

        RFP
        ===

        The (Global) Rational Fracion Polynomial method is a SIMO MDOF frequency
        domain modal parameter estimation method based on the rational fraction
        formulation of the FRF. In the frequency band of interest each measured
        FRF is approximated with its analytical rational fraction form, then by
        solving for the roots of both the numerator and denominator polynomial,
        the modal parameters are determined. The Least Squares method is used,
        making the system of equations, which is used to calculate the polynomial
        coefficients of the analytical rational fraction function, a linear one.
        To improve numerical stability, orthogonal polynomials are used insted of
        ordinary ones. The former are generated using the Forsythe method.
        
        Literature:
            [1] Richardson, M. H., Formenti, D. L., Parameter Estimation from
                Frequency Response Measurements using Rational Fraction Polynomials,
                Proceedings of the 1st International Modal Analysis Conference
                (IMAC 1), Orlando, Florida, U. S. A., 1982, pp. 167-181
            [2] Richardson, M. H., Formenti, D. L., Global Curve Fitting of Frequency
                Response Measurements using the Rational Fraction Polynomial Method,
                Proceedings of the 3rd International Modal Analysis Conference
                (IMAC 3), Orlando, Florida, U. S. A., 1985, pp. 390-397
            [3] Maia, N. M. M., Silva, J. M. M., Theoretical and Experimental Modal
                Analysis, Wiley, 1997

        LSCE
        ===

        Partly based on: https://github.com/openmodal/OpenModal/blob/master/OpenModal/analysis/lsce.py

        The Least-Squares Complex Exponential (LSCE) method is a time-domain
        linear Least Squares estimator for modal parameter estimation introduced
        in [1]. It takes a SIMO set of FRFs as input, converts them to IRFs and
        fits the modal parameters in a global sense to determine the poles.
        
        Literature:
            [1] Brown, D. L., Allemang, R. J., Zimmermann, R., Mergeay, M.,
                "Parameter Estimation Techniques For Modal Analysis"
                SAE Technical Paper Series, No. 790221, 1979
            [2] Allemang, R. J., Avitabile, P., Handbook of Experimental Structural Dynamics,
                Springer New York, 2022. doi: 10.1007/978-1-4614-4547-0.
            [3] Kerschen, G., Golinval, J.-C., Experimental Modal Analysis,
                https://web.archive.org/web/20181123113036/http://www.ltas-vis.ulg.ac.be/cmsms/uploads/File/Mvibr_notes.pdf

        """

        if show_progress:
            def tqdm_range(x): return tqdm(x, ncols=100)
        else:
            def tqdm_range(x): return x

        self.all_poles = []
        self.pole_freq = []
        self.pole_damping_ratio = []
        self.partfactors = []

        # Pole estimators rely on log/sqrt operations that emit numpy
        # RuntimeWarnings (divide by zero, invalid value) for poles that are
        # rejected anyway. Suppress them locally so user code isn't affected.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            if method == 'lscf':
                self._get_poles_lscf(tqdm_range)

            elif method == 'lsce':
                self._get_poles_lsce(tqdm_range)

            elif method == 'rfp':
                self._get_poles_rfp(tqdm_range)

            elif method == 'rfp segment':
                self._get_poles_rfp_segment(tqdm_range)

            else:
                raise Exception(
                    f'''no method "{method}". Currently only the "lscf" method,
                    the "lsce" method, the "rfp" method and the "rfp segment"
                    are implemented.''')

    def _get_poles_lsce(self, tqdm_range):
        self.n_bands = 1
        self.len_band = len(self.freq)

        if self.freq[0] != 0:
            df = self.freq[1] - self.freq[0]
            freq_start = np.arange(0, self.freq[0], df)
            self.freq = np.hstack((freq_start, self.freq))
            self.frf = np.column_stack((np.zeros((len(freq_start), self.frf.shape[0])).T, self.frf))

        lower_ind = np.argmin(np.abs(self.freq - self.freq_lower))
        nf = 2 * (self.frf[:, lower_ind:].shape[1] - 1)
        nf_full = 2 * (self.frf.shape[1] - 1)
        nr = self.frf.shape[0]

        irf = np.fft.irfft(self.frf[:, lower_ind:], n=nf)
        # The IRF spans only the band [freq[lower_ind], freq[-1]], so its time
        # step follows from the band width, not from the full spectrum.
        freq_band_lower = self.freq[lower_ind]
        sampling_time_band = 1 / (2 * (self.freq[-1] - freq_band_lower))

        assert irf.shape[1] > 4 * self.pol_order_high, "IRF is too short for the polynomial order."

        for n in tqdm_range(range(1, self.pol_order_high + 1)):
            #n = current pol order
            nq = 2*n #number of coefficients in the polynomial
            nt = irf.shape[1] - nq - 1 #number of time points that are usable

             # Create the Hankel matrix --> general shape is A_{ij} = a_{i+j}
            H_size = (nt, nq)
            ii = np.arange(H_size[0]).reshape(-1, 1)
            jj = np.arange(H_size[1]).reshape(1, -1)
            ij = ii + jj

            H_all = np.take_along_axis(
                irf[:, None, :],     # shape (nr, 1, nt)
                ij[None, :, :],      # shape (1, nt, nq)
                axis=2
            )
            H = np.vstack(H_all)

            # Create the vector for the RHS
            h_size = (nt, )
            h_all = irf[:, nq:(nt+nq-1)+1]
            h = h_all.reshape(-1, 1)

            beta, res, _, _ = np.linalg.lstsq(H, -h) # solve H @ beta = -h
            beta = np.append(beta, 1)  # append beta_{n} = 1 that is not solved in SoE
            sr = np.roots(beta[::-1]) # beta[0] is the constant term, beta[n] is the highest order term --> flip

            #sr = sr[np.isfinite(sr) & (np.abs(sr) < 1.0)]
            poles = (np.log(sr) / sampling_time_band).astype(complex)
            poles += 1j * 2.0*np.pi*freq_band_lower # shift back from the band to absolute frequency

            f_poles, zeta = tools.complex_freq_to_freq_and_damp(poles)

            # ToDo: make this a parameterized option
            valid_mask = (np.abs(f_poles) > self.freq_lower) & (np.abs(f_poles) < self.freq_upper * 0.99)
            amt_rejected = np.sum(~valid_mask)
            if amt_rejected > 0:
                #ToDo: add a warning to the (a?) logger and stop printing as it is very slow & verbose
                #print(f'Warning: {amt_rejected} poles were rejected because they are not in the frequency range ({self.freq_lower} Hz < f_pole < {self.freq_upper} Hz).')
                pass

            # Identical to approch for LSCF
            if self.get_participation_factors:
                _t = companion(beta[::-1]) #nq x nq
                _v, _w = np.linalg.eig(_t)
                self.partfactors.append(_w[-1, valid_mask]) 

            f_poles = f_poles[valid_mask]
            zeta = zeta[valid_mask]
            poles = poles[valid_mask]

            self.all_poles.append(poles)
            self.pole_freq.append(f_poles)
            self.pole_damping_ratio.append(zeta)

    def _get_poles_lscf(self, tqdm_range):
        self.n_bands = 1
        self.len_band = len(self.freq)

        if self.freq[0] != 0:
            df = self.freq[1] - self.freq[0]
            freq_start = np.arange(0, self.freq[0], df)
            self.freq = np.hstack((freq_start, self.freq))
            self.frf = np.column_stack((np.zeros((len(freq_start), self.frf.shape[0])).T, self.frf))

        lower_ind = np.argmin(np.abs(self.freq - self.freq_lower))
        # With the 0 Hz line in the band, the estimated denominator comes out
        # mirrored across the unit circle (all poles unstable), so the band
        # always starts at the first line above 0 Hz (issue #34).
        lower_ind = max(lower_ind, 1)
        n = self.pol_order_high * 2
        nf = 2 * (self.frf.shape[1] - 1)
        nr = self.frf.shape[0]

        indices_s = np.arange(-n, n+1)
        indices_t = np.arange(n+1)

        sk = -_irfft_adjusted_lower_limit(self.frf, lower_ind, indices_s)
        t = _irfft_adjusted_lower_limit(
            self.frf.real**2 + self.frf.imag**2, lower_ind, indices_t)
        r = -(np.fft.irfft(np.ones(lower_ind), n=nf))[indices_t]*nf
        r[0] += nf

        s = []
        for i in range(nr):
            s.append(toeplitz(sk[i, n:], sk[i, :n+1][::-1]))
        t = toeplitz(np.sum(t[:, :n+1], axis=0))
        r = toeplitz(r)

        # Ascending polynomial order pole computation
        for j in tqdm_range(range(2, n+1, 2)):
            d = 0
            rinv = np.linalg.inv(r[:j+1, :j+1])
            for i in range(nr):
                snew = s[i][:j+1, :j+1]
                d -= np.dot(np.dot(snew[:j+1, :j+1].T,
                                    rinv), snew[:j+1, :j+1])   # sum
            d += t[:j+1, :j+1]

            a0an1 = np.linalg.solve(-d[0:j, 0:j], d[0:j, j])
            # the numerator coefficients
            sr = np.roots(np.append(a0an1, 1)[::-1])

            # Z-domain (for discrete-time domain model)
            poles = -np.log(sr) / self.sampling_time

            if self.get_participation_factors:
                _t = companion(np.append(a0an1, 1)[::-1])
                _v, _w = np.linalg.eig(_t)
                self.partfactors.append(_w[-1, :])

            f_pole, ceta = tools.complex_freq_to_freq_and_damp(poles)

            self.all_poles.append(poles)
            self.pole_freq.append(f_pole)
            self.pole_damping_ratio.append(ceta)

    def _get_poles_rfp(self, tqdm_range):
        self.n_bands = 1
        self.len_band = len(self.freq)

        n = self.pol_order_high
        if n > 20:
            warnings.warn(
                'rfp and rfp_segment methods are currently not optimized for '
                'high polynomial order; capping pol_order_high to 20 for this '
                'call (self.pol_order_high is left unchanged).',
                stacklevel=2,
            )
            n = 20

        lower_ind = np.argmin(np.abs(self.freq - self.freq_lower))
        self.frf = self.frf[:, lower_ind:]
        self.freq = self.freq[lower_ind:]
        self.omega = 2 * np.pi * self.freq

        # Frequency scaling
        freq_scal_fact = np.max(self.omega)
        self.freq /= freq_scal_fact
        self.omega = 2 * np.pi * self.freq
        frf = self.frf

        # Ascending polynomial order pole computation
        for j in tqdm_range(range(1, n+1)):
            m = 20

            # Izračun polov v skaliranem fr. območju
            sB, B, poles = RFP_poles(self.omega, frf, m, j)

            # Izračun skaliranih lastnih frevenc
            f_pole, ceta = tools.complex_freq_to_freq_and_damp(poles)

            f_pole *= freq_scal_fact
            omega_pole = 2 * np.pi * f_pole

            # Izračun "pravih" polov
            poles = -omega_pole * ceta + 1j * omega_pole * np.sqrt(1 - ceta**2)

            self.all_poles.append(poles)
            self.pole_freq.append(f_pole)
            self.pole_damping_ratio.append(ceta)

        self.freq *= freq_scal_fact
        self.omega *= freq_scal_fact

    def _get_poles_rfp_segment(self, tqdm_range):
        n = self.pol_order_high
        if n > 20:
            warnings.warn(
                'rfp and rfp_segment methods are currently not optimized for '
                'high polynomial order; capping pol_order_high to 20 for this '
                'call (self.pol_order_high is left unchanged).',
                stacklevel=2,
            )
            n = 20
        self.len_band = 800

        lower_ind = np.argmin(np.abs(self.freq - self.freq_lower))
        self.frf = self.frf[:, lower_ind:]
        self.freq = self.freq[lower_ind:]
        self.omega = 2 * np.pi * self.freq

        n_full_bands = len(self.freq) // self.len_band
        self.n_bands = n_full_bands + 1
        cutoff_ind = n_full_bands * self.len_band
        n_frf = np.shape(self.frf)[0]

        omega_full_bands = np.reshape(self.omega[:cutoff_ind], (n_full_bands, self.len_band))
        frf_full_bands = np.reshape(self.frf[:, :cutoff_ind], (n_frf, n_full_bands, self.len_band))

        omega_part_band = self.omega[cutoff_ind:]
        frf_part_band = self.frf[:, cutoff_ind:]

        if n_full_bands > 0:
            for ii in tqdm_range(range(n_full_bands)): #zanka čez vse polne frekvenčne pasove

                # Frequency scaling
                freq_scal_fact = np.max(omega_full_bands[ii, :])
                omega_band = omega_full_bands[ii, :] / freq_scal_fact

                frf_band = frf_full_bands[:, ii, :]

                # Ascending polynomial order pole computation
                for j in range(1, n+1):
                    m = 20 #2 * j

                    # Izračun polov v skaliranem fr. območju
                    sB, B, poles = RFP_poles(omega_band, frf_band, m, j)

                    # Izračun skaliranih lastnih frevenc
                    f_pole, ceta = tools.complex_freq_to_freq_and_damp(poles)

                    f_pole *= freq_scal_fact
                    omega_pole = 2 * np.pi * f_pole

                    # Izračun "pravih" polov
                    poles = -omega_pole * ceta + 1j * omega_pole * np.sqrt(1 - ceta**2)

                    self.all_poles.append(poles)
                    self.pole_freq.append(f_pole)
                    self.pole_damping_ratio.append(ceta)

        # Izračun polov delnega frekvenčnega pasu
        # Frequency scaling
        freq_scal_fact = np.max(omega_part_band)
        omega_part_band_scal = omega_part_band / freq_scal_fact

        # Ascending polynomial order pole computation
        for j in tqdm_range(range(1, n+1)):
            m = 20 #2 * j

            # Izračun polov v skaliranem fr. območju
            sB, B, poles = RFP_poles(omega_part_band_scal, frf_part_band, m, j)

            # Izračun skaliranih lastnih frevenc
            f_pole, ceta = tools.complex_freq_to_freq_and_damp(poles)

            f_pole *= freq_scal_fact
            omega_pole = 2 * np.pi * f_pole

            # Izračun "pravih" polov
            poles = -omega_pole * ceta + 1j * omega_pole * np.sqrt(1 - ceta**2)

            self.all_poles.append(poles)
            self.pole_freq.append(f_pole)
            self.pole_damping_ratio.append(ceta)

    def select_poles(self, gui='auto'):
        """Select stable poles from stability chart.

        Interactive pole selection is possible. Identification of natural
        frequency and damping coefficients is executed on-the-fly,
        as well as computing the reconstructed FRF and modal constants.

        :param gui: toolkit for the chart window: ``'qt'`` (needs PySide6 or
            PyQt6, e.g. ``pip install "sdypy-EMA[qt]"``), ``'tk'``, or
            ``'auto'`` to use Qt when a Qt binding is installed and Tk otherwise.
        :type gui: str, optional

        The identification can be done in two ways:
        
        1. Using stability chart

        >>> a.select_poles() # pick poles
        >>> a.natural_freq # natural frequencies
        >>> a.damping_ratio # damping coefficients
        >>> a.frf_reconstructed # reconstructed FRF matrix
        >>> a.A # modal constants (a.A[:, -2:] are Lower and Upper residual)

        2. Using approximate natural frequencies

        >>> approx_nat_freq = [234, 545]
        >>> a.select_closest_poles(approx_nat_freq)
        >>> a.natural_freq # natural frequencies
        >>> a.damping_ratio # damping coefficients
        >>> frf_reconstructed, A = a.get_constants() # reconstruction
        """
        if gui not in ('auto', 'qt', 'tk'):
            raise ValueError(f'gui must be "auto", "qt" or "tk", not {gui!r}.')

        try:
            import matplotlib  # imported here so that EMA imports without it
        except ImportError as err:
            raise ImportError(
                'matplotlib is required for the stability chart '
                '(Model.select_poles()); install it, or use '
                'Model.select_closest_poles() instead.'
            ) from err

        if gui in ('auto', 'qt'):
            try:
                from matplotlib.backends import qt_compat  # raises ImportError without a Qt binding
            except ImportError as err:
                if gui == 'qt':
                    raise ImportError(
                        'The Qt stability chart needs PySide6 or PyQt6; install '
                        'one, e.g. pip install "sdypy-EMA[qt]".'
                    ) from err
            else:
                from .pole_picking_qt import select_poles_qt
                select_poles_qt(self)
                return

        if tk is None:
            raise RuntimeError(
                'No GUI toolkit is available for the stability chart. Install '
                'PySide6 or PyQt6 (pip install "sdypy-EMA[qt]") or tkinter, or '
                'use Model.select_closest_poles() instead.'
            )
        root = tk.Tk()
        _ = SelectPoles(self, root)
        root.mainloop()
        root.destroy()

    def _select_closest_poles_on_the_fly(self):
        """
        On-the-fly selection of the closest poles.        
        """
        y_ind = int(np.argmin(np.abs(np.arange(0, len(self.pole_freq)
                                               )-self.y_data_pole)))  # Find closest pole order
        # Find cloeset frequency
        sel = np.argmin(np.abs(self.pole_freq[y_ind] - self.x_data_pole))

        self.pole_idx.append([y_ind, sel])
        self.natural_freq.append(self.pole_freq[y_ind][sel])
        self.damping_ratio.append(self.pole_damping_ratio[y_ind][sel])

    def select_closest_poles(self, approx_nat_freq, f_window=50, fn_temp=0.001, xi_temp=0.05):
        """
        Identification of natural frequency and damping.

        If `approx_nat_freq` is used, the method finds closest poles of the polynomial.

        :param approx_nat_freq: Approximate natural frequency value
        :type approx_nat_freq: list
        :param f_window: width of the optimization frequency window when searching for stable poles
        :type f_window: float, int
        """
        pole_idx = []
        sel_ind = []

        Nmax = self.pol_order_high
        poles = self.all_poles
        # _stabilization compares each pole order against the previous one;
        # the elementwise division emits RuntimeWarnings on zero/NaN entries
        # that are filtered out via the test masks below.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            fn_temp, xi_temp, test_fn, test_xi = stabilization._stabilization(
                poles, self.n_bands * Nmax, err_fn=fn_temp, err_xi=xi_temp)
        # select the stable poles
        b = np.argwhere((test_fn > 0) & ((test_xi > 0) & (xi_temp > 0)))

        mask = np.zeros_like(fn_temp)
        mask[b[:, 0], b[:, 1]] = 1  # mask the unstable poles
        f_stable = fn_temp * mask
        xi_stable = xi_temp * mask
        f_stable[f_stable != f_stable] = 0
        xi_stable[xi_stable != xi_stable] = 0

        self.f_stable = f_stable
        f_windows = [
            f_window//i for i in range(2, 100) if f_window//i > 3] + [2]
        for i, fr in enumerate(approx_nat_freq):
            # Optimize the approximate frequency
            def fun(x, f_step):
                f = x[0]
                _f_stable = f_stable[(f_stable > (fr - f_step))
                                     & (f_stable < (fr + f_step))]
                return _f_stable.flatten() - f

            for f_w in f_windows:
                sol = least_squares(lambda x: fun(x, f_w), x0=[fr])
                fr = sol.x[0]

            # Select the closest frequency
            f_sel = np.argmin(np.abs(f_stable - fr))
            f_sel = np.unravel_index(f_sel, f_stable.shape)

            # The pole index is known (f_sel[1])
            # The frequency index for this pole order is not known
            # A reconstructed pole is compared with existing poles to
            # get the index of the pole.
            sel = np.argmin(np.abs(self.pole_freq[f_sel[1]] - fr))
            selected_pole = -xi_temp[f_sel]*(2*np.pi*fn_temp[f_sel]) + 1j*(
                2*np.pi*fn_temp[f_sel])*np.sqrt(1-xi_temp[f_sel]**2)
            _sel = np.argmin(np.abs(self.all_poles[f_sel[1]] - selected_pole))

            pole_idx.append([f_sel[1], _sel])
            sel_ind.append([f_sel[1], f_sel[0]])

        sel_ind = np.asarray(sel_ind, dtype=int)
        self.pole_idx = np.asarray(pole_idx, dtype=int)

        self.natural_freq = f_stable[sel_ind[:, 1], sel_ind[:, 0]]
        self.damping_ratio = xi_stable[sel_ind[:, 1], sel_ind[:, 0]]

    def get_constants(self, method='lsfd', whose_poles='own', FRF_ind='all',
                      freq_lower=None, freq_upper=None, complex_mode=True, upper_r=True, lower_r=True, least_squares_type='new',
                      *, f_lower=None, f_upper=None):
        """
        Least square frequency domain 1D (Participation factor excluded)

        :param whose_poles: Whose poles to use, defaults to 'own'
        :type whose_poles: object or string ('own'), optional
        :param FRF_ind: FRF at which location to reconstruct, defaults to 'all'
        :type FRF_ind: int or 'all', optional
        :param freq_lower: lower limit on frequency for reconstruction. If None, self.freq_lower is used, defaults to None
        :type freq_lower: float, optional
        :param freq_upper: upper limit on frequency for reconstruction. If None, self.freq_upper is used, defaults to None
        :type freq_upper: float, optional
        :param complex_mode: Currently unused; kept for backwards compatibility.
        :type complex_mode: bool, optional
        :param upper_r: Compute upper residual, defaults to True
        :type upper_r: bool, optional
        :param lower_r: Compute lower residual, defaults to True
        :type lower_r: bool, optional
        :param f_lower: deprecated; use ``freq_lower`` instead.
        :param f_upper: deprecated; use ``freq_upper`` instead.
        :return: reconstructed FRFs and modal constants ``(frf_reconstructed, A)``.
        """
        if method not in ['lsfd', 'lsfd_proportional']:
            raise Exception(
                f'no method "{method}".')

        if FRF_ind != 'all':
            warnings.warn(
                "The 'FRF_ind' argument of get_constants is currently ignored; "
                "modal constants and reconstructed FRFs are always returned "
                "for all locations.",
                DeprecationWarning,
                stacklevel=2,
            )
        if complex_mode is not True:
            warnings.warn(
                "The 'complex_mode' argument of get_constants is currently "
                "ignored; modal constants are always returned as complex "
                "values. Use Model.normal_mode() to obtain real mode shapes.",
                DeprecationWarning,
                stacklevel=2,
            )
        if least_squares_type != 'new':
            warnings.warn(
                "The 'least_squares_type' argument of get_constants is "
                "currently ignored.",
                DeprecationWarning,
                stacklevel=2,
            )

        if f_lower is not None:
            warnings.warn(
                "f_lower is deprecated; use freq_lower instead",
                DeprecationWarning,
                stacklevel=2,
            )
            reject_both('f_lower', 'freq_lower', freq_lower, None)
            freq_lower = f_lower
        if f_upper is not None:
            warnings.warn(
                "f_upper is deprecated; use freq_upper instead",
                DeprecationWarning,
                stacklevel=2,
            )
            reject_both('f_upper', 'freq_upper', freq_upper, None)
            freq_upper = f_upper

        if whose_poles == 'own':
            whose_poles = self

        pole_idx = np.asarray(whose_poles.pole_idx, dtype=int)
        n_poles = pole_idx.shape[0]
        poles = []
        for i in range(n_poles):
            poles.append(whose_poles.all_poles[pole_idx[i, 0]][pole_idx[i, 1]])
        poles = np.asarray(poles)

        # concatenate frequency and FRF array
        if freq_lower is None:
            freq_lower = self.freq_lower

        if freq_upper is None:
            freq_upper = self.freq_upper

        lower_idx = _freq_to_index(self.freq, freq_lower, 'freq_lower')
        upper_idx = _freq_to_index(self.freq, freq_upper, 'freq_upper')

        # Modal constant identification. LSFD residual terms divide by
        # omega, which is zero at DC; suppress those warnings locally.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            if method == 'lsfd':
                self.A, self.frf_reconstructed, self.LR, self.UR = LSFD(poles, self.frf, self.freq, lower_r, upper_r, lower_idx, upper_idx, self.frf_form)
            elif method == 'lsfd_proportional':
                self.A, self.frf_reconstructed, self.LR, self.UR = LSFD_proportional(poles, self.frf, self.freq, lower_r, upper_r, lower_idx, upper_idx, self.frf_form)

        # Scale with the driving point to obtain the modal shapes
        if self.driving_point is not None:
            scale = self.A[self.driving_point]**(0.5)
            self.phi = self.A/scale

        return self.frf_reconstructed, self.A
       
    def FRF_reconstruct(self, FRF_ind):
        """
        Reconstruct FRF based on modal constants.

        .. deprecated:: 0.28.0
            Use the :func:`get_constants` method instead.

        :param FRF_ind: Reconstruct FRF on location with this index, int
        :return: Reconstructed FRF
        """
        warnings.warn("FRF_reconstruct() is deprecated and will be removed in a future version. Use the 'get_constants' method instead.", DeprecationWarning)
        if not hasattr(self, 'omega'):
            self.omega = 2*np.pi*self.freq
        if not hasattr(self, 'poles'):
            self.poles = self.all_poles[self.pole_idx[:,0], self.pole_idx[:,1]]

        FRF_true = np.zeros(len(self.omega), complex)
        for n in range(self.A.shape[1]):
            FRF_true += (self.A[FRF_ind, n] /
                         (1j*self.omega - self.poles[n])) + \
                (np.conjugate(self.A[FRF_ind, n]) /
                 (1j*self.omega - np.conjugate(self.poles[n])))

        FRF_true += -self.LR[FRF_ind] / \
            (self.omega**2) + self.UR[FRF_ind]
        return FRF_true

    def auto_mac(self):
        """
        Auto Modal Assurance Criterion.

        :return: autoMAC matrix
        """
        if not hasattr(self, 'A'):
            raise Exception('Mode shape matrix not defined.')
        return tools.MAC(self.A, self.A)

    def autoMAC(self):
        """
        .. deprecated::
            Use :meth:`auto_mac` instead.
        """
        warnings.warn(
            "autoMAC is deprecated; use auto_mac instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.auto_mac()

    @property
    def frf_type(self):
        """Deprecated attribute; use ``frf_form`` instead."""
        warnings.warn(
            "frf_type is deprecated; use frf_form instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.frf_form

    def normal_mode(self):
        """Transform the complex mode shape matrix self.A to normal mode shape.
       
        The real mode shape should have the maximum correlation with
        the original complex mode shape. The vector that is most correlated
        with the complex mode, is the real part of the complex mode when it is
        rotated so that the norm of its real part is maximized. [1]
       
        Literature:
            [1] Gladwell, H. Ahmadian GML, and F. Ismail.
                "Extracting Real Modes from Complex Measured Modes."
       
        :return: normal mode shape
        """
        if not hasattr(self, 'A'):
            raise Exception('Mode shape matrix not defined.')
       
        return normal_modes.complex_to_normal_mode(self.A)

    def print_modal_data(self):
        """
        Show modal data in a table-like structure.
        """
        print('   Nat. f.      Damping')
        print(23*'-')
        for i, f in enumerate(self.natural_freq):
            print(f'{i+1}) {f:6.1f}\t{self.damping_ratio[i]:5.4f}')
    
    def write_uff(self, filename, name, rsp_dir, ref_dir):
        """
        Export modal data to a UFF file.

        :param filename: The file to write to (.uff)
        :type filename: str
        :param name: Response and reference entity name
        :param rsp_dir: Response direction:
            - 1 - +X Translation       4 - +X Rotation
            - -1 - -X Translation      -4 - -X Rotation
            - 2 - +Y Translation       5 - +Y Rotation
            - -2 - -Y Translation      -5 - -Y Rotation
            - 3 - +Z Translation       6 - +Z Rotation
            - -3 - -Z Translation      -6 - -Z Rotation
        :param ref_dir: Reference direction:
             same options as for parameter rsp_dir  
        """
        print('Warning: This is an experimental feature and will be further developed.')

        uffwrite = pyuff.UFF(filename)

        eigval_data_to_write = {'type':58,
                'func_type': 1, #0 - general; 22 - eigenvalue
                'rsp_node': 1, #
                'rsp_dir': rsp_dir,  #0 - scalar
                'ref_dir': ref_dir,  #0 - scalar
                'ref_node': 1, #
                'data': self.natural_freq,
                'x': np.arange(np.shape(self.natural_freq)[0]) + 1,
                'id1': 'id1', 
                'rsp_ent_name': name,
                'ref_ent_name': name,
                'abscissa_spacing':1,
                'abscissa_spec_data_type':1, #general
                'ordinate_spec_data_type':18, #frequency
                'orddenom_spec_data_type':13 #
                }
        uffwrite.write_sets(eigval_data_to_write, 'add')

        damp_data_to_write = {'type':58,
                'func_type': 1, #0 - general;
                'rsp_node': 1, #
                'rsp_dir': rsp_dir,  #0 - scalar
                'ref_dir': ref_dir,  #0 - scalar
                'ref_node': 1, #
                'data': self.damping_ratio,
                'x': np.arange(np.shape(self.damping_ratio)[0]) + 1,
                'id1': 'id1', 
                'rsp_ent_name': name,
                'ref_ent_name': name,
                'abscissa_spacing':1,
                'abscissa_spec_data_type':1, #general
                'ordinate_spec_data_type':1, #general
                'orddenom_spec_data_type':13 #
                }
        uffwrite.write_sets(damp_data_to_write, 'add')

        for i in range(np.shape(self.normal_mode())[1]):
            eigvec_data_to_write = {'type':58,
                    'func_type': 1, #0 - general; 23 = eigenvector
                    'rsp_node': 1, #
                    'rsp_dir': rsp_dir,  #0 - scalar
                    'ref_dir': ref_dir,  #0 - scalar
                    'ref_node':1, # 
                    'data': self.normal_mode()[:, i],
                    'x': np.arange(np.shape(self.normal_mode())[0]),
                    'id1': 'id1', 
                    'rsp_ent_name': name,
                    'ref_ent_name': name,
                    'abscissa_spacing':1,
                    'abscissa_spec_data_type':1, #general
                    'ordinate_spec_data_type':1, #general
                    'orddenom_spec_data_type':13 #
                    }
            uffwrite.write_sets(eigvec_data_to_write, 'add')


def _irfft_adjusted_lower_limit(x, low_lim, indices):
    """
    Compute the ifft of real matrix x with adjusted summation limits:
    ::
        y(j) = sum[k=-n-2, ... , -low_lim-1, low_lim, low_lim+1, ... n-2, n-1] x[k] * exp(sqrt(-1)*j*k* 2*pi/n),
        j =-n-2, ..., -low_limit-1, low_limit, low_limit+1, ... n-2, n-1

    :param x: Single-sided real array to Fourier transform.
    :param low_lim: lower limit index of the array x.
    :param indices: list of indices of interest
    :return: Fourier transformed two-sided array x with adjusted lower limit.
             Retruns values.

    Source: https://github.com/openmodal/OpenModal/blob/master/OpenModal/fft_tools.py
    """

    nf = 2 * (x.shape[1] - 1)
    a = (np.fft.irfft(x, n=nf)[:, indices]) * nf
    if low_lim == 0:
        return a  # np.fft.irfft of an empty array returns uninitialised memory
    b = (np.fft.irfft(x[:, :low_lim], n=nf)[:, indices]) * nf

    return a - b


def LSFD_old(poles, frf, freq, lower_r, upper_r, lower_idx=None, upper_idx=None, frf_form=None, *,
             frf_type=None, lower_ind=None, upper_ind=None):
    """Identification of the modal constants using the Least-Squares Frequency Domain method.

    :param poles: poles, identified with the LSCF
    :param frf: the measured Frequeny Response Functions
    :param freq: the frequency vector [Hz]
    :param lower_r: bool, include the lower residuals
    :param upper_r: bool, include the upper residuals
    :param lower_idx: index of the lower frequency limit
    :param upper_idx: index of the upper frequency limit
    :param frf_form: type of the FRF, must be 'receptance', 'mobility' or 'accelerance'
    :param frf_type: deprecated; use ``frf_form`` instead.
    :param lower_ind: deprecated; use ``lower_idx`` instead.
    :param upper_ind: deprecated; use ``upper_idx`` instead.
    """
    if frf_type is not None:
        warnings.warn(
            "frf_type is deprecated; use frf_form instead",
            DeprecationWarning,
            stacklevel=2,
        )
        frf_form = frf_type
    if frf_form is None:
        raise TypeError("LSFD_old() missing required argument: 'frf_form'")
    if lower_ind is not None:
        warnings.warn(
            "lower_ind is deprecated; use lower_idx instead",
            DeprecationWarning,
            stacklevel=2,
        )
        reject_both('lower_ind', 'lower_idx', lower_idx, None)
        lower_idx = lower_ind
    if upper_ind is not None:
        warnings.warn(
            "upper_ind is deprecated; use upper_idx instead",
            DeprecationWarning,
            stacklevel=2,
        )
        reject_both('upper_ind', 'upper_idx', upper_idx, None)
        upper_idx = upper_ind
    if lower_idx is None or upper_idx is None:
        raise TypeError("LSFD_old() missing required arguments: 'lower_idx' and 'upper_idx'")
    nr_poles = len(poles)
    frf_ = frf[:, lower_idx:upper_idx]
    freq_ = freq[lower_idx:upper_idx]

    TA = TA_construction(poles, freq_, lower_r, upper_r)
    AT = np.linalg.pinv(TA)
    FRF_r_i = np.concatenate([np.real(frf_.T),np.imag(frf_.T)])
    A_LSFD = AT @ FRF_r_i

    A = (A_LSFD[0:2*nr_poles:2, :] + 1.j*A_LSFD[1:2*nr_poles+1:2, :]).T

    # FRF reconstruction
    FRF_rec_ = TA_construction(poles, freq, lower_r, upper_r) @ A_LSFD
    FRF_rec = (FRF_rec_[:len(freq),:] + FRF_rec_[len(freq):,:]*1.j).T


    # Get the upper and lower residuals
    if upper_r and lower_r:
        LR = A_LSFD[-4, :]+1.j*A_LSFD[-3, :]
        UR = A_LSFD[-2, :]+1.j*A_LSFD[-1, :]

    elif lower_r:
        LR = A_LSFD[-2, :]+1.j*A_LSFD[-1, :]
        UR = 0

    elif upper_r:
        LR = 0
        UR = A_LSFD[-2, :]+1.j*A_LSFD[-1, :]

    return A, FRF_rec, LR, UR


def TA_construction(poles, freq, lower_r, upper_r):
    """Construct a matrix for the modal constant identification.

    The real and imaginary parts must be separated.
    """
    nr_poles = len(poles)
    nr_freq = len(freq)

    omega = 2*np.pi*freq

    if omega[0] == 0:
        omega[0] = 1.e-2

    omega_ = omega[:, None]

    if upper_r and lower_r:
        TA = np.zeros([2*nr_freq, 2*nr_poles + 4])
    elif upper_r:
        TA = np.zeros([2*nr_freq, 2*nr_poles + 2])
    elif lower_r:
        TA = np.zeros([2*nr_freq, 2*nr_poles + 2])
    else:
        TA = np.zeros([2*nr_freq, 2*nr_poles])

    # Initialization
    TA = np.zeros([2*nr_freq, 2*nr_poles + 4])

    # Eigenmodes contribution
    TA[:nr_freq, 0:2*nr_poles:2] =    (-np.real(poles))/(np.real(poles)**2+(omega_-np.imag(poles))**2)+\
                                (-np.real(poles))/(np.real(poles)**2+(omega_+np.imag(poles))**2)
    TA[nr_freq:, 0:2*nr_poles:2] =    (-(omega_-np.imag(poles)))/(np.real(poles)**2+(omega_-np.imag(poles))**2)+\
                                (-(omega_+np.imag(poles)))/(np.real(poles)**2+(omega_+np.imag(poles))**2)
    TA[:nr_freq, 1:2*nr_poles+1:2] =  ((omega_-np.imag(poles)))/(np.real(poles)**2+(omega_-np.imag(poles))**2)+\
                                (-(omega_+np.imag(poles)))/(np.real(poles)**2+(omega_+np.imag(poles))**2)
    TA[nr_freq:, 1:2*nr_poles+1:2] =  (-np.real(poles))/(np.real(poles)**2+(omega_-np.imag(poles))**2)+\
                                (np.real(poles))/(np.real(poles)**2+(omega_+np.imag(poles))**2)

    # Lower and upper residuals contribution
    if upper_r and lower_r:
        TA[:nr_freq, -4] = -1/(omega**2)
        TA[nr_freq:, -3] = -1/(omega**2)
        TA[:nr_freq, -2] = np.ones(nr_freq)
        TA[nr_freq:, -1] = np.ones(nr_freq)
    elif lower_r:
        TA[:nr_freq, -2] = -1/(omega**2)
        TA[nr_freq:, -1] = -1/(omega**2)
    elif upper_r:
        TA[:nr_freq, -2] = np.ones(nr_freq)
        TA[nr_freq:, -1] = np.ones(nr_freq)

    return TA


def LSFD_proportional(poles, frf, freq, lower_r, upper_r, lower_idx=None, upper_idx=None, frf_form=None, *,
                      frf_type=None, lower_ind=None, upper_ind=None):
    """Identification of the modal constants using the Least-Squares Frequency Domain
    method, where the real-valued modal constants (proportional damping) are assumed.

    :param poles: poles, identified with the LSCF
    :param frf: the measured Frequeny Response Functions
    :param freq: the frequency vector [Hz]
    :param lower_r: bool, include the lower residuals
    :param upper_r: bool, include the upper residuals
    :param lower_idx: index of the lower frequency limit
    :param upper_idx: index of the upper frequency limit
    :param frf_form: type of the FRF, must be 'receptance', 'mobility' or 'accelerance'
    :param frf_type: deprecated; use ``frf_form`` instead.
    :param lower_ind: deprecated; use ``lower_idx`` instead.
    :param upper_ind: deprecated; use ``upper_idx`` instead.
    """
    if frf_type is not None:
        warnings.warn(
            "frf_type is deprecated; use frf_form instead",
            DeprecationWarning,
            stacklevel=2,
        )
        frf_form = frf_type
    if frf_form is None:
        raise TypeError("LSFD_proportional() missing required argument: 'frf_form'")
    if lower_ind is not None:
        warnings.warn(
            "lower_ind is deprecated; use lower_idx instead",
            DeprecationWarning,
            stacklevel=2,
        )
        reject_both('lower_ind', 'lower_idx', lower_idx, None)
        lower_idx = lower_ind
    if upper_ind is not None:
        warnings.warn(
            "upper_ind is deprecated; use upper_idx instead",
            DeprecationWarning,
            stacklevel=2,
        )
        reject_both('upper_ind', 'upper_idx', upper_idx, None)
        upper_idx = upper_ind
    if lower_idx is None or upper_idx is None:
        raise TypeError("LSFD_proportional() missing required arguments: 'lower_idx' and 'upper_idx'")
    frf = frf.T

    omega = 2*np.pi*freq[:, None]

    f, xi = tools.complex_freq_to_freq_and_damp(poles)
    w = 2*np.pi*f

    # flexible terms
    if frf_form == 'receptance':
        p1F = (w**2 - omega**2) / (4 * xi**2 * omega**2 * w**2 + (-omega**2 + w**2)**2) # real part
        p2F = (-2 * xi * omega * w) / (4 * xi**2 * omega**2 * w**2 + (-omega**2 + w**2)**2) # imag part
    elif frf_form == 'mobility':
        p1F = (2 * xi * omega**2 * w) / (4 * xi**2 * omega**2 * w**2 + (-omega**2 + w**2)**2) # real part
        p2F = (-omega**3 + omega * w**2) / (4 * xi**2 * omega**2 * w**2 + (-omega**2 + w**2)**2) # imag part
    elif frf_form == 'accelerance':
        p1F = (omega**4 - omega**2 * w**2) / (4 * xi**2 * omega**2 * w**2 + (-omega**2 + w**2)**2) # real part
        p2F = (2 * xi * omega**3 * w) / (4 * xi**2 * omega**2 * w**2 + (-omega**2 + w**2)**2) # imag part

    if lower_r == True:
        # lower residuals
        if frf_form == 'receptance':
            p1L = np.kron(np.array([1, 0]), -1/omega**2)
            p2L = np.kron(np.array([0, 1]), -1/omega**2)
        elif frf_form == 'mobility':
            p1L = np.kron(np.array([1, 0]), 1/omega) # real and imag part is switched because of frequency-domain derivation
            p2L = np.kron(np.array([0, 1]), -1/omega)
        elif frf_form == 'accelerance':
            p1L = np.kron(np.array([1, 0]), np.ones(freq.shape[0])[:, np.newaxis])
            p2L = np.kron(np.array([0, 1]), np.ones(freq.shape[0])[:, np.newaxis])


    if upper_r == True:
        if frf_form == 'receptance':
            p1U = np.kron(np.array([1, 0]), np.ones(freq.shape[0])[:, np.newaxis])
            p2U = np.kron(np.array([0, 1]), np.ones(freq.shape[0])[:, np.newaxis])
        elif frf_form == 'mobility':
            p1U = np.kron(np.array([1, 0]), -omega)
            p2U = np.kron(np.array([0, 1]), omega)
        elif frf_form == 'accelerance':
            p1U = np.kron(np.array([1, 0]), -omega**2)
            p2U = np.kron(np.array([0, 1]), -omega**2)
       
    if lower_r == True and upper_r == True:
        P = np.block([[p1F, p1L, p1U], [p2F, p2L, p2U]])
    elif lower_r == True and upper_r == False:
        P = np.block([[p1F, p1L], [p2F, p2L]])
    elif lower_r == False and upper_r == True:
        P = np.block([[p1F, p1U], [p2F, p2U]])
    elif lower_r == False and upper_r == False:
        P = np.block([[p1F], [p2F]])
       
    Y = np.block([[frf.real], [frf.imag]])
   
    # Lower and upper frequency limit mask
    mask = np.zeros(Y.shape[0], dtype=bool)
    mask[lower_idx:upper_idx] = True
    mask[frf.shape[0]+lower_idx:frf.shape[0]+upper_idx] = True

    A_ = np.linalg.lstsq(P[mask], Y[mask])[0].T
    # modal constants
    A = A_[:, :w.shape[0]]
   
    # residuals
    if lower_r == True and upper_r == True:
        if frf_form == 'mobility':
            LR = A_[:, -3] + 1j*A_[:, -4]
            UR = A_[:, -1] + 1j*A_[:, -2]
        else:
            LR = A_[:, -4] + 1j*A_[:, -3]
            UR = A_[:, -2] + 1j*A_[:, -1]

    elif lower_r == True and upper_r == False:
        if frf_form == 'mobility':
            LR = A_[:, -1] + 1j*A_[:, -2]
        else:
            LR = A_[:, -2] + 1j*A_[:, -1]
        UR = np.zeros(frf.shape[1], dtype=complex)
    elif lower_r == False and upper_r == True:
        LR = np.zeros(frf.shape[1], dtype=complex)
        if frf_form == 'mobility':
            UR = A_[:, -1] + 1j*A_[:, -2]
        else:
            UR = A_[:, -2] + 1j*A_[:, -1]
    elif lower_r == False and upper_r == False:
        LR = np.zeros(frf.shape[1], dtype=complex)
        UR = np.zeros(frf.shape[1], dtype=complex)
   
    # FRF reconstruction
    FRF_rec_ = np.einsum("fp,op", P, A_)
    FRF_rec_r, FRF_rec_i = np.split(FRF_rec_, 2, axis=0)
    FRF_rec = (FRF_rec_r + 1.j*FRF_rec_i).T
   
    return A, FRF_rec, LR, UR


def LSFD(poles, frf, freq, lower_r, upper_r, lower_idx=None, upper_idx=None, frf_form=None, *,
         frf_type=None, lower_ind=None, upper_ind=None):
    """Identification of the modal constants using the Least-Squares Frequency Domain
    method, where the real-valued modal constants (proportional damping) are assumed.

    :param poles: poles, identified with the LSCF or RFP
    :param frf: the measured Frequeny Response Functions
    :param freq: the frequency vector [Hz]
    :param lower_r: bool, include the lower residuals
    :param upper_r: bool, include the upper residuals
    :param lower_idx: index of the lower frequency limit
    :param upper_idx: index of the upper frequency limit
    :param frf_form: type of the FRF, must be 'receptance', 'mobility' or 'accelerance'
    :param frf_type: deprecated; use ``frf_form`` instead.
    :param lower_ind: deprecated; use ``lower_idx`` instead.
    :param upper_ind: deprecated; use ``upper_idx`` instead.
    """
    if frf_type is not None:
        warnings.warn(
            "frf_type is deprecated; use frf_form instead",
            DeprecationWarning,
            stacklevel=2,
        )
        frf_form = frf_type
    if frf_form is None:
        raise TypeError("LSFD() missing required argument: 'frf_form'")
    if lower_ind is not None:
        warnings.warn(
            "lower_ind is deprecated; use lower_idx instead",
            DeprecationWarning,
            stacklevel=2,
        )
        reject_both('lower_ind', 'lower_idx', lower_idx, None)
        lower_idx = lower_ind
    if upper_ind is not None:
        warnings.warn(
            "upper_ind is deprecated; use upper_idx instead",
            DeprecationWarning,
            stacklevel=2,
        )
        reject_both('upper_ind', 'upper_idx', upper_idx, None)
        upper_idx = upper_ind
    if lower_idx is None or upper_idx is None:
        raise TypeError("LSFD() missing required arguments: 'lower_idx' and 'upper_idx'")
    frf = frf.T

    omega = 2*np.pi*freq[:, None]

    f, xi = tools.complex_freq_to_freq_and_damp(poles)
    w = 2*np.pi*f

    sr = poles.real
    si = poles.imag

    # flexible terms
    if frf_form == 'receptance':
        p11 = -(sr) / (sr**2 + (-si + omega)**2) - (sr) / (sr**2 + (si + omega)**2)
        p12 = (-si + omega) / (sr**2 + (-si + omega)**2) - (si + omega) / (sr**2 + (si + omega)**2)
        p21 = (si - omega) / (sr**2 + (-si + omega)**2) - (si + omega) / (sr**2 + (si + omega)**2)
        p22 = -(sr) / (sr**2 + (-si + omega)**2) + (sr) / (sr**2 + (si + omega)**2)
    elif frf_form == 'mobility':
        p11 = (-si * omega + omega**2) / (sr**2 + (-si + omega)**2) + (si * omega + omega**2) / (sr**2 + (si + omega)**2)
        p12 = (sr * omega) / (sr**2 + (-si + omega)**2) - (sr * omega) / (sr**2 + (si + omega)**2)
        p21 = -(sr * omega) / (sr**2 + (-si + omega)**2) - (sr * omega) / (sr**2 + (si + omega)**2)
        p22 = (-si * omega + omega**2) / (sr**2 + (-si + omega)**2) - (si * omega + omega**2) / (sr**2 + (si + omega)**2)
    elif frf_form == 'accelerance':
        p11 = (sr * omega**2) / (sr**2 + (-si + omega)**2) + (sr * omega**2) / (sr**2 + (si + omega)**2)
        p12 = (si * omega**2 - omega**3) / (sr**2 + (-si + omega)**2) + (si * omega**2 + omega**3) / (sr**2 + (si + omega)**2)
        p21 = (-si * omega**2 + omega**3) / (sr**2 + (-si + omega)**2) + (si * omega**2 + omega**3) / (sr**2 + (si + omega)**2)
        p22 = (sr * omega**2) / (sr**2 + (-si + omega)**2) - (sr * omega**2) / (sr**2 + (si + omega)**2)

    if lower_r == True:
        # lower residuals
        if frf_form == 'receptance':
            p1L = np.kron(np.array([1, 0]), -1/omega**2)
            p2L = np.kron(np.array([0, 1]), -1/omega**2)
        elif frf_form == 'mobility':
            p1L = np.kron(np.array([1, 0]), 1/omega) # real and imag part is switched because of frequency-domain derivation
            p2L = np.kron(np.array([0, 1]), -1/omega)
        elif frf_form == 'accelerance':
            p1L = np.kron(np.array([1, 0]), np.ones(freq.shape[0])[:, np.newaxis])
            p2L = np.kron(np.array([0, 1]), np.ones(freq.shape[0])[:, np.newaxis])


    if upper_r == True:
        if frf_form == 'receptance':
            p1U = np.kron(np.array([1, 0]), np.ones(freq.shape[0])[:, np.newaxis])
            p2U = np.kron(np.array([0, 1]), np.ones(freq.shape[0])[:, np.newaxis])
        elif frf_form == 'mobility':
            p1U = np.kron(np.array([1, 0]), -omega)
            p2U = np.kron(np.array([0, 1]), omega)
        elif frf_form == 'accelerance':
            p1U = np.kron(np.array([1, 0]), -omega**2)
            p2U = np.kron(np.array([0, 1]), -omega**2)
       
    if lower_r == True and upper_r == True:
        P = np.block([[p11, p12, p1L, p1U], [p21, p22, p2L, p2U]])
    elif lower_r == True and upper_r == False:
        P = np.block([[p11, p12, p1L], [p21, p22, p2L]])
    elif lower_r == False and upper_r == True:
        P = np.block([[p11, p12, p1U], [p21, p22, p2U]])
    elif lower_r == False and upper_r == False:
        P = np.block([[p11, p12], [p21, p22]])
       
    Y = np.block([[frf.real], [frf.imag]])
   
    # Lower and upper frequency limit mask
    mask = np.zeros(Y.shape[0], dtype=bool)
    mask[lower_idx:upper_idx] = True
    mask[frf.shape[0]+lower_idx:frf.shape[0]+upper_idx] = True

    # weighted least squares in works
    # weights = np.tile(np.sqrt(np.arange(lower_idx, upper_idx)), 2) # with sqrt
    # W = np.diag(weights/np.max(weights))
    # weights = np.tile(np.sum(1/((freq[:, None] - f)**2 + 1e5), axis=1), 2)[mask]
    # W = np.diag(weights/np.max(weights))
    # A_ = np.linalg.lstsq(W@P[mask], W@Y[mask])[0].T


    A_ = np.linalg.lstsq(P[mask], Y[mask], rcond=None)[0].T
    # modal constants
    Ar, Ai = np.split(A_[:, :2*w.shape[0]], 2, axis=1)
    A = Ar + 1j*Ai

   
    # residuals
    if lower_r == True and upper_r == True:
        if frf_form == 'mobility':
            LR = A_[:, -3] + 1j*A_[:, -4]
            UR = A_[:, -1] + 1j*A_[:, -2]
        else:
            LR = A_[:, -4] + 1j*A_[:, -3]
            UR = A_[:, -2] + 1j*A_[:, -1]

    elif lower_r == True and upper_r == False:
        if frf_form == 'mobility':
            LR = A_[:, -1] + 1j*A_[:, -2]
        else:
            LR = A_[:, -2] + 1j*A_[:, -1]
        UR = np.zeros(frf.shape[1], dtype=complex)
    elif lower_r == False and upper_r == True:
        LR = np.zeros(frf.shape[1], dtype=complex)
        if frf_form == 'mobility':
            UR = A_[:, -1] + 1j*A_[:, -2]
        else:
            UR = A_[:, -2] + 1j*A_[:, -1]
    elif lower_r == False and upper_r == False:
        LR = np.zeros(frf.shape[1], dtype=complex)
        UR = np.zeros(frf.shape[1], dtype=complex)
   
    # FRF reconstruction
    FRF_rec_ = np.einsum("fp,op", P, A_)
    FRF_rec_r, FRF_rec_i = np.split(FRF_rec_, 2, axis=0)
    FRF_rec = (FRF_rec_r + 1.j*FRF_rec_i).T
   
    return A, FRF_rec, LR, UR






def generate_forsythe_polynomials(x, pol_order, weight): 
    """
    Generate orthogonal polynomials using the Forsythe method.

    Generate orthogonal polynomials using the Forsythe method. The function
    returns a matrix `matGamma` where the element `gamma_ji` means an
    orthogonal polynomial of order `i` evaluated at the jth element of `x`.

    :param x: the independent value vector
    :param pol_order: the highest order of generated Forsythe polynomilas
    :param weight: the vector of the weighting function at each element of `x`
    """

    len_x = len(x)

    Rfp = np.zeros((len_x, pol_order + 1))
    vfp = np.zeros(pol_order + 1)
    dfp = np.zeros(pol_order + 1)

    # k = 0:
    Rfp[:, 0] = 1
    vfp[0] = 0
    dfp[0] = 2 * np.sum((Rfp[:, 0])**2 * weight)

    # k = 1:
    Rfp[:, 1] = x * Rfp[:, 0]
    vfp[1] = (2 * np.sum(x * Rfp[:, 1] * Rfp[:, 0] * weight)) / dfp[0]
    dfp[1] = 2 * np.sum((Rfp[:, 1])**2 * weight)

    # k >= 2:
    for k in range(2, pol_order + 1):
        Rfp[:, k] = x * Rfp[:, k-1] - vfp[k-1] * Rfp[:, k-2]
        vfp[k] = (2 * np.sum(x * Rfp[:, k] * Rfp[:, k-1] * weight)) / dfp[k-1]
        dfp[k] = 2 * np.sum((Rfp[:, k])**2 * weight)

    Rfp /= (dfp)**(1/2)
    matGamma = (1j)**(np.arange(pol_order + 1)) * Rfp
    
    return matGamma


def RFP_poles(omega, frf, num_pol_order, denom_pol_order):
    """
    Calculate complex poles of the FRFs using the RFP method.

    Calculate the denominator polynomial coefficients and complex poles
    of the approximated FRFs using the RFP method.

    :param omega: the frequency (omega) vector
    :param frf: the measured Frequeny Response Functions
    :param num_pol_order: the numerator polynomial order
    :param denom_pol_order: the denominator polynomial order
    """

    len_omega = len(omega)
    n_frf = np.shape(frf)[0]

    sB = np.zeros((len_omega, denom_pol_order + 1), dtype=complex)
    
    for k in range(denom_pol_order + 1):
        sB[:, k] = (1j * omega)**k

    # Uteži za generiranje ortogonalnih polinomov
    qp = np.ones_like(omega, dtype=int)
    qt = (np.abs(frf))**2

    I = np.identity(denom_pol_order)

    # Generiranje ortogonalnih polinomov števca (enaki za vse FRF-je, odvisni le od frekvenc)
    matPhi = generate_forsythe_polynomials(omega, num_pol_order, qp)
    matP = matPhi

    for j in range(n_frf): #zanka čez vse FRF-je

        # Generiranje ortogonalnih polinomov imenovalca (za vsak FRF)
        matTheta = generate_forsythe_polynomials(omega, denom_pol_order, qt[j])
        matT_ = np.diag(frf[j]) @ matTheta
        matT = matT_[:, :-1]
        vecW = matT_[:, -1]

        X = -2 * np.real(np.conj(matP).T @ matT)
        H = 2 * np.real(np.conj(matP).T @ vecW)

        Tbd = np.linalg.pinv(sB[:, :-1]) @ matTheta[:, :-1]
        R = np.linalg.pinv(sB[:, :-1]) @ (matTheta[:, -1] - sB[:, -1])

        Ug = (I - X.T @ X) @ np.linalg.inv(Tbd)
        Vg = Ug @ R - X.T @ H

        if j == 0:
            Ut = Ug
            Vt = Vg
        else:
            Ut = np.vstack((Ut, Ug))
            Vt = np.hstack((Vt, Vg))

    # Koeficienti polinoma v imenovalcu
    B = np.linalg.inv(Ut.T @ Ut) @ Ut.T @ Vt
    B = np.append(B, 1)

    # Poli racionalne funkcije
    sr = np.roots(B[::-1])

    return sB, B, sr