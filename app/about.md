### What is happening

**The data.** SKIPP'D, from Stanford University, pairs a fish-eye sky camera with a 30-kW
rooftop solar array: one 64 x 64 sky image and one power reading per minute, from March 2017 to
October 2019. NOAA's GFS weather model adds a forecast of cloud cover, sunlight, humidity and
wind for the site. Twenty days, ten sunny and ten cloudy, are held out for testing.

**Clear-sky index.** First the app works out what the panels *would* produce under a
cloudless sky at each moment, learned from the data as an upper envelope of past output.
Dividing the real output by it gives the clear-sky index: 1 means full sun, 0.3 means a thick
cloud. Every model forecasts this index, so the predictable daily arc of the sun is taken
care of.

**The methods**

- *Persistence*: power in 15 minutes = power now.
- *Smart persistence*: the clear-sky index stays as it is now. This is the standard yardstick.
- *Weather forecast + power history*: a neural network using the last 10 minutes of power,
  the sun's position and the latest GFS forecast.
- *Sky camera only*: a convolutional neural network that sees three sky images, taken 10, 5
  and 0 minutes before the forecast.
- *Sky camera + weather + history*: both of the above, fused in one network.

**Reading the scores.** *Skill* is how much lower a method's error is than smart persistence.
On sunny days nothing changes, so smart persistence is nearly perfect and there is little to
gain. The cloudy days are where the camera earns its keep.
